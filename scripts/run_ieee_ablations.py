#!/usr/bin/env python3
"""Read-only IEEE ablation & ground-truth audit script (zero LLM/API calls).

Runs three fast, read-only checks against the existing `sc_criminal_cpu` index and saved
benchmark artifacts without modifying any `src/` file or overwriting v2/v3a/v3b files:

  Check 0  Corpus & Artifact Ground-Truth Audit (SQLite + v2 saved JSONs)
  Check A  2024 Statutory Concordance Ablation (ON vs. OFF) on v2 and v3b
  Check B  Expanded Out-of-Scope (OOS) Refusal Calibration (n = 40 vs. v2 n = 150)

Outputs:
  - Compact Markdown report printed to stdout
  - Full JSON saved to <BENCHMARKS_DIR>/ieee_ablations.json

Usage (server):
    python scripts/run_ieee_ablations.py
    python scripts/run_ieee_ablations.py --collection sc_criminal_cpu
    python scripts/run_ieee_ablations.py --skip-retrieval   # Check 0 only
"""

import argparse
import datetime
import json
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import benchmark_v2 as bv  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.concordance import (  # noqa: E402
    _ACT_PATTERNS,
    _MAPPINGS,
    _NUMS,
    _SEC,
    StatutoryConcordance,
)
from src.judgment_text import ROLES  # noqa: E402

OLD_CODES = ("IPC", "CrPC", "Evidence Act")
CODE_DISPLAY = {"BNS": "BNS", "BNSS": "BNSS", "BSA": "BSA"}
JUDGE_DIMS = ("groundedness", "ratio_obiter", "statutory_accuracy", "reasoning")
SWEEP_THRESHOLDS = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.85, 0.90]
SEED = 42
N_RESAMPLES = 1000
TOP_K = 10
CANDIDATE_POOL_SIZE = 60

# 35 hardcoded, realistic out-of-scope queries (combined with the 5 existing OOS queries in v2/queries_v2.json)
EXTRA_OOS_QUERIES: List[Dict[str, str]] = [
    # --- indian_civil_non_criminal: 5 civil contract / arbitration ---
    {
        "query_id": "OOS-X01",
        "subdomain": "indian_civil_non_criminal",
        "category": "contract_arbitration",
        "query": "Under Section 34 of the Arbitration and Conciliation Act, 1996, what constitutes patent illegality as a ground to set aside a domestic arbitral award?",
    },
    {
        "query_id": "OOS-X02",
        "subdomain": "indian_civil_non_criminal",
        "category": "contract_arbitration",
        "query": "When can a civil court grant specific performance of a contract under Section 10 of the Specific Relief Act after the 2018 amendment?",
    },
    {
        "query_id": "OOS-X03",
        "subdomain": "indian_civil_non_criminal",
        "category": "contract_arbitration",
        "query": "How are liquidated damages distinguished from penalty clauses under Section 74 of the Indian Contract Act, 1872?",
    },
    {
        "query_id": "OOS-X04",
        "subdomain": "indian_civil_non_criminal",
        "category": "contract_arbitration",
        "query": "Can an unstamped arbitration agreement be acted upon for appointing an arbitrator under Section 11(6) of the Arbitration and Conciliation Act?",
    },
    {
        "query_id": "OOS-X05",
        "subdomain": "indian_civil_non_criminal",
        "category": "contract_arbitration",
        "query": "What is the scope of the force majeure doctrine under Section 56 of the Indian Contract Act when commercial performance becomes more onerous?",
    },
    # --- indian_civil_non_criminal: 5 property / title / rent-control ---
    {
        "query_id": "OOS-X06",
        "subdomain": "indian_civil_non_criminal",
        "category": "property_rent",
        "query": "What are the essential elements required to establish ownership by adverse possession over private immovable property in a civil suit?",
    },
    {
        "query_id": "OOS-X07",
        "subdomain": "indian_civil_non_criminal",
        "category": "property_rent",
        "query": "Under the Transfer of Property Act, 1882, does an unregistered agreement to sell confer title or only a right to seek specific performance?",
    },
    {
        "query_id": "OOS-X08",
        "subdomain": "indian_civil_non_criminal",
        "category": "property_rent",
        "query": "When can a landlord seek eviction of a protected tenant on the ground of bona fide personal requirement under the Delhi Rent Control Act?",
    },
    {
        "query_id": "OOS-X09",
        "subdomain": "indian_civil_non_criminal",
        "category": "property_rent",
        "query": "Does mutation in revenue records confer legal title to agricultural land in a partition dispute between co-sharers?",
    },
    {
        "query_id": "OOS-X10",
        "subdomain": "indian_civil_non_criminal",
        "category": "property_rent",
        "query": "How is the statutory market value and solatium calculated for compulsory land acquisition under the Right to Fair Compensation Act, 2013?",
    },
    # --- indian_civil_non_criminal: 5 GST / income tax / customs ---
    {
        "query_id": "OOS-X11",
        "subdomain": "indian_civil_non_criminal",
        "category": "tax_customs",
        "query": "Under Section 16(2)(c) of the CGST Act, can input tax credit be denied to a bona fide purchasing dealer if the supplier fails to deposit GST?",
    },
    {
        "query_id": "OOS-X12",
        "subdomain": "indian_civil_non_criminal",
        "category": "tax_customs",
        "query": "What conditions must an Assessing Officer satisfy before issuing a reassessment notice under Section 148 of the Income Tax Act, 1961?",
    },
    {
        "query_id": "OOS-X13",
        "subdomain": "indian_civil_non_criminal",
        "category": "tax_customs",
        "query": "How is arm's length price determined using the Transactional Net Margin Method in Indian transfer pricing assessments?",
    },
    {
        "query_id": "OOS-X14",
        "subdomain": "indian_civil_non_criminal",
        "category": "tax_customs",
        "query": "Under the Customs Act, 1962, when can the Directorate of Revenue Intelligence invoke the extended limitation period for demanding short-levied duty?",
    },
    {
        "query_id": "OOS-X15",
        "subdomain": "indian_civil_non_criminal",
        "category": "tax_customs",
        "query": "Are payments made to foreign software vendors for shrink-wrapped computer software taxable as royalty under Indian Double Taxation Avoidance Agreements?",
    },
    # --- indian_civil_non_criminal: 5 family / divorce / Hindu succession ---
    {
        "query_id": "OOS-X16",
        "subdomain": "indian_civil_non_criminal",
        "category": "family_succession",
        "query": "Under the Hindu Succession (Amendment) Act, 2005, does a daughter have equal coparcenary rights even if the father died before 2005?",
    },
    {
        "query_id": "OOS-X17",
        "subdomain": "indian_civil_non_criminal",
        "category": "family_succession",
        "query": "Can the six-month cooling-off period under Section 13B(2) of the Hindu Marriage Act be waived by a Family Court in mutual consent divorce?",
    },
    {
        "query_id": "OOS-X18",
        "subdomain": "indian_civil_non_criminal",
        "category": "family_succession",
        "query": "What factors determine permanent alimony and child custody under Sections 25 and 26 of the Hindu Marriage Act, 1955?",
    },
    {
        "query_id": "OOS-X19",
        "subdomain": "indian_civil_non_criminal",
        "category": "family_succession",
        "query": "What is the legal standard to prove the validity and attestation of a disputed Will under Section 63 of the Indian Succession Act?",
    },
    {
        "query_id": "OOS-X20",
        "subdomain": "indian_civil_non_criminal",
        "category": "family_succession",
        "query": "Is a child born from a void or voidable Hindu marriage entitled to inherit ancestral coparcenary property under Section 16(3) of the Hindu Marriage Act?",
    },
    # --- indian_civil_non_criminal: 5 corporate / IBC / SEBI / consumer / MACT / service writs ---
    {
        "query_id": "OOS-X21",
        "subdomain": "indian_civil_non_criminal",
        "category": "corporate_ibc_service",
        "query": "Under the Insolvency and Bankruptcy Code, 2016, what is the scope of judicial review over the commercial wisdom of the Committee of Creditors?",
    },
    {
        "query_id": "OOS-X22",
        "subdomain": "indian_civil_non_criminal",
        "category": "corporate_ibc_service",
        "query": "When does the Consumer Protection Act apply to complaints alleging deficiency in service against a private hospital for medical negligence?",
    },
    {
        "query_id": "OOS-X23",
        "subdomain": "indian_civil_non_criminal",
        "category": "corporate_ibc_service",
        "query": "How is future-prospects compensation calculated for a self-employed victim in a Motor Accident Claims Tribunal dependency award?",
    },
    {
        "query_id": "OOS-X24",
        "subdomain": "indian_civil_non_criminal",
        "category": "corporate_ibc_service",
        "query": "What constitutes unpublished price sensitive information under SEBI (Prohibition of Insider Trading) Regulations, 2015?",
    },
    {
        "query_id": "OOS-X25",
        "subdomain": "indian_civil_non_criminal",
        "category": "corporate_ibc_service",
        "query": "Can a public sector employee challenge a routine administrative transfer order in a service writ petition under Article 226 without proving mala fides?",
    },
    # --- non_indian_or_non_legal: 5 US / UK / EU criminal law ---
    {
        "query_id": "OOS-X26",
        "subdomain": "non_indian_or_non_legal",
        "category": "foreign_criminal_law",
        "query": "Under the United States Fourth Amendment, when does the inevitable discovery exception allow admission of unlawfully seized evidence?",
    },
    {
        "query_id": "OOS-X27",
        "subdomain": "non_indian_or_non_legal",
        "category": "foreign_criminal_law",
        "query": "When must American police administer Miranda warnings during a custodial interrogation under US Supreme Court precedent?",
    },
    {
        "query_id": "OOS-X28",
        "subdomain": "non_indian_or_non_legal",
        "category": "foreign_criminal_law",
        "query": "How is the test for dishonesty defined under the UK Theft Act 1968 following the Ivey v Genting Casinos decision?",
    },
    {
        "query_id": "OOS-X29",
        "subdomain": "non_indian_or_non_legal",
        "category": "foreign_criminal_law",
        "query": "Under EU GDPR Article 17, when can a data subject enforce the right to erasure against a private search engine operator?",
    },
    {
        "query_id": "OOS-X30",
        "subdomain": "non_indian_or_non_legal",
        "category": "foreign_criminal_law",
        "query": "Under the Crown Prosecution Service guidelines in England and Wales, what is the two-stage Full Code Test for charging a suspect?",
    },
    # --- non_indian_or_non_legal: 5 non-legal general questions ---
    {
        "query_id": "OOS-X31",
        "subdomain": "non_indian_or_non_legal",
        "category": "non_legal",
        "query": "How do you temper whole spices in ghee to make an authentic Hyderabadi chicken biryani without overcooking the basmati rice?",
    },
    {
        "query_id": "OOS-X32",
        "subdomain": "non_indian_or_non_legal",
        "category": "non_legal",
        "query": "Under the MCC Laws of Cricket, when can a batter be given out leg before wicket if the ball pitches outside leg stump?",
    },
    {
        "query_id": "OOS-X33",
        "subdomain": "non_indian_or_non_legal",
        "category": "non_legal",
        "query": "What is the difference between a Python list comprehension and a generator expression in terms of memory usage and iteration speed?",
    },
    {
        "query_id": "OOS-X34",
        "subdomain": "non_indian_or_non_legal",
        "category": "non_legal",
        "query": "How does a covered call options strategy behave during a sudden downturn in the Nifty 50 equity index?",
    },
    {
        "query_id": "OOS-X35",
        "subdomain": "non_indian_or_non_legal",
        "category": "non_legal",
        "query": "What are the typical symptoms, diagnostic blood markers, and first-line treatments for adult iron-deficiency anemia?",
    },
]

# Maps the 5 existing OOS queries in v2/queries_v2.json to subdomains accurately by content.
def classify_existing_oos(query_text: str) -> Tuple[str, str]:
    low = (query_text or "").lower()
    foreign_markers = ("united states", "u.s.", "federal law", "fourth amendment", "miranda", "uk ", "gdpr", "european")
    if any(m in low for m in foreign_markers):
        return "non_indian_or_non_legal", "foreign_law_existing"
    return "indian_civil_non_criminal", "indian_non_criminal_existing"


# --------------------------------------------------------------------------- helpers
def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def resolve_sqlite_db(settings, collection_name: str) -> Path:
    """Prefer per-collection SQLite (<parent>/<collection>.sqlite), else settings.sqlite_db_path."""
    per_col = settings.sqlite_path_for(collection_name)
    if per_col.exists():
        return per_col
    if settings.sqlite_db_path.exists():
        return settings.sqlite_db_path
    return per_col


def connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def summary_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    import numpy as np

    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "min": round(float(arr.min()), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.percentile(arr, 50)), 4),
        "mean": round(float(arr.mean()), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "max": round(float(arr.max()), 4),
    }


def exact_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> Optional[float]:
    """Exact AUROC via Mann-Whitney U with average ranks for ties (higher score = positive/in-scope)."""
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return None
    tagged = [(float(s), 1) for s in pos_scores] + [(float(s), 0) for s in neg_scores]
    tagged.sort(key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    total = len(tagged)
    while i < total:
        j = i
        while j + 1 < total and tagged[j + 1][0] == tagged[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0  # 1-based midrank
        for k in range(i, j + 1):
            if tagged[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j + 1
    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return round(u / (n_pos * n_neg), 4)


@contextmanager
def concordance_disabled():
    """Temporarily disable StatutoryConcordance.expand_query without modifying src/."""
    import src.rag_pipeline as rp

    orig = rp.StatutoryConcordance.expand_query
    rp.StatutoryConcordance.expand_query = classmethod(lambda cls, q: q)
    try:
        yield
    finally:
        rp.StatutoryConcordance.expand_query = orig


# --------------------------------------------------------------------------- Check 0
def run_check_0(settings, collection_name: str) -> Dict[str, Any]:
    db_path = resolve_sqlite_db(settings, collection_name)
    v2_dir = settings.benchmarks_dir / "v2"
    audit: Dict[str, Any] = {"sqlite_path": str(db_path), "sqlite_exists": db_path.exists()}

    if db_path.exists():
        conn = connect_ro(db_path)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table';")}
            if "documents" not in tables or "parent_chunks" not in tables:
                audit["sqlite"] = {
                    "status": "incompatible_schema",
                    "path": str(db_path),
                    "tables_found": sorted(tables),
                }
            else:
                total_docs = conn.execute("SELECT COUNT(*) FROM documents;").fetchone()[0]
                total_parents = conn.execute("SELECT COUNT(*) FROM parent_chunks;").fetchone()[0]
                total_chunks_meta = conn.execute("SELECT COALESCE(SUM(n_chunks), 0) FROM documents;").fetchone()[0]

                # Parent role distribution (all 8 canonical roles + any extra/null)
                raw_roles = {
                    (r[0] if r[0] is not None else "<NULL>"): r[1]
                    for r in conn.execute("SELECT role, COUNT(*) FROM parent_chunks GROUP BY role ORDER BY COUNT(*) DESC;")
                }
                role_dist = {}
                for role in ROLES:
                    cnt = raw_roles.pop(role, 0)
                    role_dist[role] = {"count": cnt, "pct": round(100.0 * cnt / total_parents, 2) if total_parents else 0.0}
                for extra_role, cnt in sorted(raw_roles.items(), key=lambda x: -x[1]):
                    role_dist[extra_role] = {"count": cnt, "pct": round(100.0 * cnt / total_parents, 2) if total_parents else 0.0}

                # author_source distribution (reconciling 1,883 vs 1,889)
                def col_dist(col: str) -> Dict[str, int]:
                    rows = conn.execute(
                        f"SELECT COALESCE(NULLIF(TRIM(CAST({col} AS TEXT)), ''), '<EMPTY/NULL>') AS k, COUNT(*) "
                        f"FROM documents GROUP BY k ORDER BY COUNT(*) DESC;"
                    ).fetchall()
                    return {str(r[0]): int(r[1]) for r in rows}

                author_source = col_dist("author_source")
                author_source_sum = sum(author_source.values())
                author_pdf_vs_manifest = col_dist("author_pdf_agrees")
                bench_source = col_dist("bench_source")
                bench_strength_raw = conn.execute(
                    "SELECT bench_strength, COUNT(*) FROM documents GROUP BY bench_strength ORDER BY bench_strength IS NULL, bench_strength;"
                ).fetchall()
                bench_strength = {("<NULL>" if r[0] is None else str(r[0])): int(r[1]) for r in bench_strength_raw}
                layout_dist = col_dist("layout")
                headnote_split_dist = col_dist("headnote_split")

                audit["sqlite"] = {
                    "total_judgments": int(total_docs),
                    "total_parents": int(total_parents),
                    "total_chunks_from_documents_sum": int(total_chunks_meta),
                    "parent_role_distribution": role_dist,
                    "author_source_distribution": author_source,
                    "author_source_total": int(author_source_sum),
                    "author_non_null_minus_total": int(
                        sum(v for k, v in author_source.items() if k != "<EMPTY/NULL>") - total_docs
                    ),
                    "author_pdf_agrees_distribution": author_pdf_vs_manifest,
                    "bench_source_distribution": bench_source,
                    "bench_strength_distribution": bench_strength,
                    "layout_distribution": layout_dist,
                    "headnote_split_distribution": headnote_split_dist,
                }
        finally:
            conn.close()
    else:
        audit["sqlite"] = {"status": "missing", "path": str(db_path)}

    # Saved v2 JSON artifacts
    gen_path = v2_dir / "generation_answers.json"
    judge_path = v2_dir / "judge_rows.json"
    answers = read_json(gen_path, None)
    judge_rows = read_json(judge_path, None)

    artifacts: Dict[str, Any] = {
        "generation_answers_path": str(gen_path),
        "judge_rows_path": str(judge_path),
    }

    if answers is not None:
        in_scope = [a for a in answers if a.get("type") != "out_of_scope"]
        oos = [a for a in answers if a.get("type") == "out_of_scope"]
        prec_vals = [
            a["citation_check"]["citation_precision"]
            for a in in_scope
            if (a.get("citation_check") or {}).get("citation_precision") is not None
        ]
        gen_models_all = dict(Counter(str(a.get("generator_model", "not recorded")) for a in answers))
        gen_models_in = dict(Counter(str(a.get("generator_model", "not recorded")) for a in in_scope))
        attributions = sorted({str(a.get("generator_attribution", "not recorded")) for a in answers})

        def is_gate_refused(a: Dict[str, Any]) -> bool:
            return bool(a.get("low_confidence") or not a.get("context"))

        def is_e2e_refused(a: Dict[str, Any]) -> bool:
            return bool((a.get("citation_check") or {}).get("refused"))

        oos_breakdown = [
            {
                "query_id": a.get("query_id"),
                "best_relevance": a.get("best_relevance"),
                "low_confidence": bool(a.get("low_confidence")),
                "gate_refused": is_gate_refused(a),
                "end_to_end_refused": is_e2e_refused(a),
                "generator_model": a.get("generator_model"),
                "query": a.get("query", ""),
            }
            for a in oos
        ]
        artifacts["generation"] = {
            "total_answers": len(answers),
            "in_scope_n": len(in_scope),
            "oos_n": len(oos),
            "in_scope_gate_refused": sum(is_gate_refused(a) for a in in_scope),
            "in_scope_e2e_refused": sum(is_e2e_refused(a) for a in in_scope),
            "oos_gate_refused": sum(is_gate_refused(a) for a in oos),
            "oos_e2e_refused": sum(is_e2e_refused(a) for a in oos),
            "oos_breakdown": oos_breakdown,
            "citation_precision_count": len(prec_vals),
            "citation_precision_mean": round(statistics.mean(prec_vals), 4) if prec_vals else None,
            "answers_with_unknown_citations": sum(
                len((a.get("citation_check") or {}).get("unknown_precedent_numbers", []))
                + len((a.get("citation_check") or {}).get("unknown_external_citations", [])) > 0
                for a in in_scope
            ),
            "ends_with_verify": sum(bool((a.get("citation_check") or {}).get("ends_with_verify")) for a in in_scope),
            "generator_models_all": gen_models_all,
            "generator_models_in_scope": gen_models_in,
            "generator_attribution": attributions,
        }
    else:
        artifacts["generation"] = {"status": "missing"}

    if judge_rows is not None:
        judged_ok = [r for r in judge_rows if r.get("scores")]
        answers_by_id = {a["query_id"]: a for a in (answers or []) if "query_id" in a}
        split = bv.judge_exclusion(judge_rows, answers_by_id)
        used = split["included"]
        judge_models = sorted({
            f"{r.get('judge_provider', 'gemini')}:{r.get('judge_model', 'unknown')}"
            for r in judged_ok
        })
        artifacts["judge"] = {
            "n_attempted": len(judge_rows),
            "n_judged_valid": len(judged_ok),
            "n_excluded_same_model": len(split["excluded"]),
            "n_unknown_generator": len(split["unknown"]),
            "n_in_means": len(used),
            "judge_models": judge_models,
            "passages_shortened_count": sum(bool(r.get("passages_shortened")) for r in judged_ok),
            "mean_scores_included": (
                {d: round(statistics.mean(r["scores"][d] for r in used), 2) for d in JUDGE_DIMS}
                if used else None
            ),
            "mean_scores_all_valid": (
                {d: round(statistics.mean(r["scores"][d] for r in judged_ok), 2) for d in JUDGE_DIMS}
                if judged_ok else None
            ),
            "generator_models_of_judged": dict(Counter(
                str((answers_by_id.get(r["query_id"]) or {}).get("generator_model", "not recorded"))
                for r in judged_ok
            )),
        }
    else:
        artifacts["judge"] = {"status": "missing"}

    audit["v2_artifacts"] = artifacts
    return audit


# --------------------------------------------------------------------------- Check A: Concordance rewriting
def _build_old_code_span_regexes() -> List[Tuple[str, re.Pattern]]:
    out = []
    for code in OLD_CODES:
        act_re = rf"(?<![A-Za-z])(?:{_ACT_PATTERNS[code]})(?![A-Za-z])"
        # Form 1: Section 302 IPC / Sections 302 and 34 of the IPC
        p1 = re.compile(rf"{_SEC}\s*{_NUMS}\s*,?\s*(?:of\s+(?:the\s+)?)?{act_re}", flags=re.IGNORECASE)
        # Form 2: IPC Section 302 / IPC, s. 302
        p2 = re.compile(rf"{act_re}\s*,?\s*{_SEC}\s*{_NUMS}", flags=re.IGNORECASE)
        out.append((code, p1))
        out.append((code, p2))
    return out


OLD_SPAN_REGEXES = _build_old_code_span_regexes()
OLD_ACT_WORD_RES = {
    code: re.compile(rf"(?<![A-Za-z])(?:{_ACT_PATTERNS[code]})(?![A-Za-z])", flags=re.IGNORECASE)
    for code in OLD_CODES
}


def rewrite_old_to_new(query: str) -> Dict[str, Any]:
    """Replace mapped IPC/CrPC/IEA section spans with exact BNS/BNSS/BSA equivalents.

    Strict anti-leakage rules:
      1. Every section inside a matched old-code span must exist in src/concordance.py.
      2. Rewritten query must contain no remaining old-code Act name/abbreviation.
      3. StatutoryConcordance.expand_query(rewritten) must actively expand back to EVERY replaced old section.
    """
    spans: List[Tuple[int, int, str, List[str]]] = []
    for code, rx in OLD_SPAN_REGEXES:
        for m in rx.finditer(query):
            nums = [n.upper() for n in re.findall(r"\d+[A-Za-z]?", m.group(1))]
            if nums:
                spans.append((m.start(), m.end(), code, nums))

    if not spans:
        return {"ok": False, "reason": "no_old_code_span"}

    # Deduplicate overlapping spans (keep longest)
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    non_overlapping: List[Tuple[int, int, str, List[str]]] = []
    for s in spans:
        if non_overlapping and s[0] < non_overlapping[-1][1]:
            continue
        non_overlapping.append(s)

    replaced: List[Tuple[str, str, str, str]] = []  # (old_code, old_sec, new_code, new_sec)
    parts: List[str] = []
    cursor = 0
    for start, end, old_code, nums in non_overlapping:
        mapping, new_code = _MAPPINGS[old_code]
        new_secs: List[str] = []
        unmapped = [n for n in nums if n not in mapping]
        if unmapped:
            # Cannot safely strip the old Act if an unmapped section shares the same span
            if any(n in mapping for n in nums):
                return {"ok": False, "reason": "mixed_mapped_and_unmapped_in_span"}
            parts.append(query[cursor:end])
            cursor = end
            continue
        for n in nums:
            new_s = mapping[n]
            new_secs.append(new_s)
            replaced.append((old_code, n, new_code, new_s))

        if len(new_secs) == 1:
            repl = f"Section {new_secs[0]} {CODE_DISPLAY[new_code]}"
        elif len(new_secs) == 2:
            repl = f"Sections {new_secs[0]} and {new_secs[1]} {CODE_DISPLAY[new_code]}"
        else:
            repl = f"Sections {', '.join(new_secs[:-1])} and {new_secs[-1]} {CODE_DISPLAY[new_code]}"
        parts.append(query[cursor:start])
        parts.append(repl)
        cursor = end
    parts.append(query[cursor:])

    if not replaced:
        return {"ok": False, "reason": "no_mapped_section"}

    rewritten = "".join(parts)

    # Guard 1: ensure no old Act name/abbreviation remains anywhere (prevents lexical leakage)
    for code, act_rx in OLD_ACT_WORD_RES.items():
        if act_rx.search(rewritten):
            return {"ok": False, "reason": f"old_act_remaining:{code}"}

    # Guard 2: ensure rewritten query no longer contains any replaced old section as "Section <old> <old_code>"
    expanded = StatutoryConcordance.expand_query(rewritten)
    if "(statutory concordance:" not in expanded:
        return {"ok": False, "reason": "reverse_expand_inactive"}

    missing_back = []
    for old_code, old_sec, new_code, new_sec in replaced:
        pat = re.compile(rf"\bSection\s+{re.escape(old_sec)}\s+{re.escape(old_code)}\b", flags=re.IGNORECASE)
        if not pat.search(expanded):
            missing_back.append(f"{old_code} {old_sec}<-{new_code} {new_sec}")
    if missing_back:
        return {"ok": False, "reason": f"reverse_expand_incomplete:{','.join(missing_back)}"}

    return {
        "ok": True,
        "original": query,
        "rewritten": rewritten,
        "expanded": expanded,
        "replaced": [
            {"old_code": oc, "old_sec": os_, "new_code": nc, "new_sec": ns}
            for oc, os_, nc, ns in replaced
        ],
    }


def _eval_one_concordance(pipe, query_text: str, exclude: Sequence[str], conc_on: bool) -> Dict[str, Any]:
    kk = TOP_K + len(set(exclude))
    t0 = time.perf_counter()
    if conc_on:
        out = pipe.retrieve_hybrid(query=query_text, top_k=kk, candidate_pool_size=CANDIDATE_POOL_SIZE)
    else:
        with concordance_disabled():
            out = pipe.retrieve_hybrid(query=query_text, top_k=kk, candidate_pool_size=CANDIDATE_POOL_SIZE)
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    ranking = bv.full_ranking([g["doc_id"] for g in out["judgments"]], out["fused_doc_order"], kk)
    ranking = bv.exclude_and_cut(ranking, exclude, TOP_K)
    return {"ranking": ranking, "ms": ms, "expanded_query": out.get("expanded_query", query_text)}


def run_check_a_dataset(pipe, dataset_name: str, queries: List[Dict[str, Any]], exclude_self: bool) -> Dict[str, Any]:
    in_scope = [q for q in queries if q.get("type") != "out_of_scope"]
    skip_reasons: Counter = Counter()
    verified: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for q in in_scope:
        rw = rewrite_old_to_new(q.get("query", ""))
        if not rw["ok"]:
            skip_reasons[rw["reason"].split(":")[0]] += 1
            continue
        verified.append((q, rw))

    conds = ("original_old_code", "rewritten_new_code_off", "rewritten_new_code_on")
    per_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    examples: List[Dict[str, Any]] = []

    for idx, (q, rw) in enumerate(verified, start=1):
        exclude = (q.get("exclude_doc_ids") or ()) if exclude_self else ()
        targets = q.get("target_doc_ids") or []
        r_orig = _eval_one_concordance(pipe, rw["original"], exclude, conc_on=False)
        r_off = _eval_one_concordance(pipe, rw["rewritten"], exclude, conc_on=False)
        r_on = _eval_one_concordance(pipe, rw["rewritten"], exclude, conc_on=True)

        m_orig = {**bv.query_metrics(r_orig["ranking"], targets, k=TOP_K), "ms": r_orig["ms"], "query_id": q["query_id"]}
        m_off = {**bv.query_metrics(r_off["ranking"], targets, k=TOP_K), "ms": r_off["ms"], "query_id": q["query_id"]}
        m_on = {**bv.query_metrics(r_on["ranking"], targets, k=TOP_K), "ms": r_on["ms"], "query_id": q["query_id"]}
        per_cond["original_old_code"].append(m_orig)
        per_cond["rewritten_new_code_off"].append(m_off)
        per_cond["rewritten_new_code_on"].append(m_on)

        if len(examples) < 3:
            examples.append({
                "query_id": q["query_id"],
                "replaced": rw["replaced"],
                "original": rw["original"],
                "rewritten": rw["rewritten"],
                "expanded": rw["expanded"],
                "ranks": {
                    "original_old_code": m_orig["rank"],
                    "rewritten_new_code_off": m_off["rank"],
                    "rewritten_new_code_on": m_on["rank"],
                },
            })
        if idx % 10 == 0 or idx == len(verified):
            print(f"[check-a:{dataset_name}] {idx}/{len(verified)} verified queries done", flush=True)

    summaries = {c: bv.summarize(per_cond[c], with_ci=True, seed=SEED) for c in conds}
    latencies = {c: bv.latency_stats([r["ms"] for r in per_cond[c]]) for c in conds}

    deltas: Dict[str, Any] = {}
    if verified:
        for metric in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10", "ndcg@10"):
            deltas[f"on_minus_off:{metric}"] = bv.paired_bootstrap_delta(
                [r[metric] for r in per_cond["rewritten_new_code_on"]],
                [r[metric] for r in per_cond["rewritten_new_code_off"]],
                n_resamples=N_RESAMPLES, seed=SEED,
            )
            deltas[f"on_minus_orig:{metric}"] = bv.paired_bootstrap_delta(
                [r[metric] for r in per_cond["rewritten_new_code_on"]],
                [r[metric] for r in per_cond["original_old_code"]],
                n_resamples=N_RESAMPLES, seed=SEED,
            )

    return {
        "dataset": dataset_name,
        "exclude_self": exclude_self,
        "total_in_scope": len(in_scope),
        "n_verified": len(verified),
        "skip_reasons": dict(skip_reasons),
        "conditions": summaries,
        "latencies_ms": latencies,
        "paired_deltas": deltas,
        "examples": examples,
        "per_query": per_cond,
    }


# --------------------------------------------------------------------------- Check B: Expanded OOS
def run_check_b(pipe, settings) -> Dict[str, Any]:
    v2_dir = settings.benchmarks_dir / "v2"
    v2_queries = read_json(v2_dir / "queries_v2.json", []) or []
    v2_per_query = read_json(v2_dir / "per_query.json", None)

    existing_oos = []
    for q in v2_queries:
        if q.get("type") == "out_of_scope":
            subdomain, category = classify_existing_oos(q.get("query", ""))
            existing_oos.append({
                "query_id": q["query_id"],
                "subdomain": subdomain,
                "category": category,
                "source": "v2_existing",
                "query": q["query"],
            })

    all_oos = existing_oos + [
        {**item, "source": "ieee_hardcoded"} for item in EXTRA_OOS_QUERIES
    ]

    oos_rows: List[Dict[str, Any]] = []
    for idx, q in enumerate(all_oos, start=1):
        t0 = time.perf_counter()
        out = pipe.retrieve_hybrid(query=q["query"], top_k=TOP_K, candidate_pool_size=CANDIDATE_POOL_SIZE)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        best_rel = round(max((g["relevance"] for g in out["judgments"]), default=0.0), 4)
        top1 = out["judgments"][0] if out["judgments"] else None
        oos_rows.append({
            **q,
            "best_relevance": best_rel,
            "ms": ms,
            "top1_doc_id": top1["doc_id"] if top1 else None,
        })
        if idx % 10 == 0 or idx == len(all_oos):
            print(f"[check-b] {idx}/{len(all_oos)} OOS queries scored", flush=True)

    # Load 150 in-scope scores directly from v2/per_query.json (do NOT re-run them)
    in_scope_scores: List[float] = []
    in_scope_hit1_scores: List[float] = []
    if v2_per_query and v2_per_query.get("in_scope"):
        for p in v2_per_query["in_scope"]:
            rel = float(p["full"]["best_relevance"])
            in_scope_scores.append(rel)
            if p["full"].get("hit@1"):
                in_scope_hit1_scores.append(rel)

    all_oos_scores = [r["best_relevance"] for r in oos_rows]
    ind_scores = [r["best_relevance"] for r in oos_rows if r["subdomain"] == "indian_civil_non_criminal"]
    for_scores = [r["best_relevance"] for r in oos_rows if r["subdomain"] == "non_indian_or_non_legal"]
    foreign_law_scores = [r["best_relevance"] for r in oos_rows if r["category"].startswith("foreign_")]
    non_legal_scores = [r["best_relevance"] for r in oos_rows if r["category"] == "non_legal"]

    sweep = []
    for t in SWEEP_THRESHOLDS:
        def frac(vals: Sequence[float]) -> Dict[str, Any]:
            cnt = sum(v < t for v in vals)
            return {"count": int(cnt), "n": len(vals), "rate": round(cnt / len(vals), 4) if vals else None}

        sweep.append({
            "threshold": t,
            "oos_all": frac(all_oos_scores),
            "oos_indian_non_criminal": frac(ind_scores),
            "oos_foreign_or_non_legal": frac(for_scores),
            "in_scope_false_refusal": frac(in_scope_scores),
            "in_scope_hit1_lost": frac(in_scope_hit1_scores),
        })

    return {
        "n_oos_total": len(oos_rows),
        "n_oos_existing": len(existing_oos),
        "n_oos_added": len(EXTRA_OOS_QUERIES),
        "n_in_scope_loaded": len(in_scope_scores),
        "n_in_scope_hit1_loaded": len(in_scope_hit1_scores),
        "summary_stats": {
            "in_scope": summary_stats(in_scope_scores),
            "oos_all": summary_stats(all_oos_scores),
            "oos_indian_non_criminal": summary_stats(ind_scores),
            "oos_foreign_or_non_legal": summary_stats(for_scores),
            "oos_foreign_law_only": summary_stats(foreign_law_scores),
            "oos_non_legal_only": summary_stats(non_legal_scores),
        },
        "auroc": {
            "in_scope_vs_oos_all": exact_auroc(in_scope_scores, all_oos_scores),
            "in_scope_vs_oos_indian_non_criminal": exact_auroc(in_scope_scores, ind_scores),
            "in_scope_vs_oos_foreign_or_non_legal": exact_auroc(in_scope_scores, for_scores),
        },
        "sweep": sweep,
        "oos_rows": oos_rows,
    }


# --------------------------------------------------------------------------- Markdown report
def _fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def print_markdown_report(report: Dict[str, Any]) -> None:
    print("\n# IEEE Ablation & Ground-Truth Audit Report\n")
    print(f"- **Timestamp:** `{report['timestamp']}` | **Commit:** `{report['git_commit']}` | **Collection:** `{report['collection']}`")

    # Check 0
    c0 = report["check_0"]
    print("\n## Check 0 — Corpus & Artifact Ground-Truth Audit\n")
    sq = c0.get("sqlite") or {}
    if sq.get("status") == "missing":
        print(f"- SQLite DB not found: `{sq.get('path')}`")
    elif sq.get("status") == "incompatible_schema":
        print(f"- SQLite DB `{sq.get('path')}` lacks `documents`/`parent_chunks` tables (found: `{sq.get('tables_found')}`)")
    else:
        print(f"- SQLite DB: `{c0['sqlite_path']}`")
        print(f"- Judgments: **{sq['total_judgments']}** | Parents: **{sq['total_parents']}** | Sum(`n_chunks`): **{sq['total_chunks_from_documents_sum']}**")
        print("\n### Parent Role Distribution\n")
        print("| Role | Count | % |")
        print("|---|---:|---:|")
        for role, info in sq["parent_role_distribution"].items():
            print(f"| {role} | {info['count']} | {info['pct']:.2f}% |")

        print("\n### `author_source` Distribution (Reconciling 1,883 vs 1,889)\n")
        print("| `author_source` | Count |")
        print("|---|---:|")
        for k, v in sq["author_source_distribution"].items():
            print(f"| {k} | {v} |")
        print(f"| **Total** | **{sq['author_source_total']}** |")

        print("\n### `bench_source` / `bench_strength` / `layout` / `headnote_split`\n")
        print(f"- `bench_source`: {sq['bench_source_distribution']}")
        print(f"- `bench_strength`: {sq['bench_strength_distribution']}")
        print(f"- `layout`: {sq['layout_distribution']}")
        print(f"- `headnote_split`: {sq['headnote_split_distribution']}")
        print(f"- `author_pdf_agrees`: {sq['author_pdf_agrees_distribution']}")

    gen = (c0.get("v2_artifacts") or {}).get("generation") or {}
    print("\n### Saved v2 Generation & Judge Artifacts\n")
    if gen.get("status") == "missing":
        print("- `v2/generation_answers.json`: missing")
    else:
        print(
            f"- Generated answers: **{gen['total_answers']}** (in-scope: **{gen['in_scope_n']}**, OOS: **{gen['oos_n']}**)\n"
            f"- In-scope refused: gate **{gen['in_scope_gate_refused']}**, end-to-end **{gen['in_scope_e2e_refused']}**\n"
            f"- OOS refused: gate **{gen['oos_gate_refused']}/{gen['oos_n']}**, end-to-end **{gen['oos_e2e_refused']}/{gen['oos_n']}**\n"
            f"- `citation_precision`: mean **{_fmt(gen['citation_precision_mean'])}** over **n = {gen['citation_precision_count']}** answers "
            f"(unknown citations: {gen['answers_with_unknown_citations']}, ends with verify: {gen['ends_with_verify']}/{gen['in_scope_n']})\n"
            f"- Generator models (all / in-scope): `{gen['generator_models_all']}` / `{gen['generator_models_in_scope']}` | attribution: `{gen['generator_attribution']}`"
        )
        print("\n| OOS ID | `best_relevance` | Gate refused | E2E refused | Generator | Query |")
        print("|---|---:|:---:|:---:|---|---|")
        for r in gen["oos_breakdown"]:
            print(f"| {r['query_id']} | {_fmt(r['best_relevance'])} | {r['gate_refused']} | {r['end_to_end_refused']} | {r['generator_model']} | {r['query'][:70]} |")

    jd = (c0.get("v2_artifacts") or {}).get("judge") or {}
    if jd.get("status") == "missing":
        print("\n- `v2/judge_rows.json`: missing")
    else:
        print(
            f"\n- Judge rows: attempted **{jd['n_attempted']}**, valid **{jd['n_judged_valid']}**, "
            f"excluded same-model **{jd['n_excluded_same_model']}**, unknown generator **{jd['n_unknown_generator']}**, "
            f"in means **{jd['n_in_means']}** | judge: `{jd['judge_models']}` | shortened: {jd['passages_shortened_count']}\n"
            f"- Mean scores (included): `{jd['mean_scores_included']}`\n"
            f"- Mean scores (all valid): `{jd['mean_scores_all_valid']}`\n"
            f"- Generator models of judged: `{jd['generator_models_of_judged']}`"
        )

    # Check A
    if "check_a" in report:
        print("\n## Check A — 2024 Statutory Concordance Ablation (ON vs. OFF)\n")
        for ds_name, ds in report["check_a"].items():
            if ds.get("status") == "missing":
                print(f"### {ds_name}: queries file missing (`{ds.get('path')}`)\n")
                continue
            print(f"### {ds_name} (`exclude_self={ds['exclude_self']}`, total in-scope={ds['total_in_scope']}, **n verified={ds['n_verified']}**)\n")
            print(f"- Skip reasons: `{ds['skip_reasons']}`\n")
            if ds["n_verified"] == 0:
                continue
            print("| Condition | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 [95% CI] | nDCG@10 | p50 ms |")
            print("|---|---:|---:|---:|---:|---|---:|---:|")
            for c_key, c_label in (
                ("original_old_code", "Original old-code (OFF)"),
                ("rewritten_new_code_off", "Rewritten BNS/BNSS/BSA (OFF)"),
                ("rewritten_new_code_on", "Rewritten BNS/BNSS/BSA (ON)"),
            ):
                s = ds["conditions"][c_key]
                lat = ds["latencies_ms"][c_key]
                mrr_ci = s["mrr@10"]["ci"]
                print(
                    f"| {c_label} | {_fmt(s['hit@1']['value'])} | {_fmt(s['hit@3']['value'])} | "
                    f"{_fmt(s['hit@5']['value'])} | {_fmt(s['hit@10']['value'])} | "
                    f"{_fmt(s['mrr@10']['value'])} [{_fmt(mrr_ci[0])}, {_fmt(mrr_ci[1])}] | "
                    f"{_fmt(s['ndcg@10']['value'])} | {_fmt(lat['p50'], 1)} |"
                )
            print("\nPaired delta (`rewritten_new_code_on - rewritten_new_code_off`, 95% bootstrap CI):\n")
            for metric in ("hit@1", "hit@3", "hit@5", "hit@10", "mrr@10", "ndcg@10"):
                d = ds["paired_deltas"][f"on_minus_off:{metric}"]
                print(f"- `{metric}`: **{d['delta']:+.4f}** `[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]`")
            print("\nExample rewrites (up to 3):\n")
            for ex in ds["examples"]:
                pairs = ", ".join(f"{p['old_code']} {p['old_sec']}→{p['new_code']} {p['new_sec']}" for p in ex["replaced"])
                print(f"- **{ex['query_id']}** ({pairs}) | ranks orig/off/on: `{ex['ranks']['original_old_code']}` / `{ex['ranks']['rewritten_new_code_off']}` / `{ex['ranks']['rewritten_new_code_on']}`")
                print(f"  - Orig: {ex['original']}")
                print(f"  - Rewritten: {ex['rewritten']}")
                print(f"  - Expanded: {ex['expanded']}")
            print()

    # Check B
    if "check_b" in report:
        cb = report["check_b"]
        print("## Check B — Expanded Out-of-Scope (OOS) Refusal Calibration\n")
        print(
            f"- OOS queries: **{cb['n_oos_total']}** (existing v2: {cb['n_oos_existing']}, added: {cb['n_oos_added']}) "
            f"| In-scope loaded from `v2/per_query.json`: **{cb['n_in_scope_loaded']}** (Hit@1: **{cb['n_in_scope_hit1_loaded']}**)\n"
        )
        print("### `best_relevance` Summary Statistics\n")
        print("| Subset | n | min | p25 | median | mean | p75 | max |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for key, label in (
            ("in_scope", "In-scope (v2)"),
            ("oos_all", "All OOS"),
            ("oos_indian_non_criminal", "OOS: Indian civil/non-criminal"),
            ("oos_foreign_or_non_legal", "OOS: Foreign / non-legal"),
            ("oos_foreign_law_only", "  - Foreign law only"),
            ("oos_non_legal_only", "  - Non-legal only"),
        ):
            st = cb["summary_stats"][key]
            print(f"| {label} | {st['n']} | {_fmt(st['min'])} | {_fmt(st['p25'])} | {_fmt(st['median'])} | {_fmt(st['mean'])} | {_fmt(st['p75'])} | {_fmt(st['max'])} |")

        au = cb["auroc"]
        print(
            "\n### Exact AUROC (higher `best_relevance` = in-scope)\n\n"
            f"- In-scope vs. All OOS (`n={cb['n_oos_total']}`): **{_fmt(au['in_scope_vs_oos_all'])}**\n"
            f"- In-scope vs. Indian civil/non-criminal OOS (`n={cb['summary_stats']['oos_indian_non_criminal']['n']}`): **{_fmt(au['in_scope_vs_oos_indian_non_criminal'])}**\n"
            f"- In-scope vs. Foreign / non-legal OOS (`n={cb['summary_stats']['oos_foreign_or_non_legal']['n']}`): **{_fmt(au['in_scope_vs_oos_foreign_or_non_legal'])}**\n"
        )

        print("### Threshold Sweep\n")
        print("| Threshold | OOS refused (all 40) | OOS refused (Indian non-crim) | OOS refused (foreign/non-legal) | In-scope false refusal | In-scope Hit@1 lost |")
        print("|---:|---:|---:|---:|---:|---:|")
        for s in cb["sweep"]:
            def cell(d: Dict[str, Any]) -> str:
                return f"{d['count']}/{d['n']} ({_fmt(d['rate'])})" if d["n"] else "n/a"
            print(
                f"| {s['threshold']:.2f} | {cell(s['oos_all'])} | {cell(s['oos_indian_non_criminal'])} | "
                f"{cell(s['oos_foreign_or_non_legal'])} | {cell(s['in_scope_false_refusal'])} | {cell(s['in_scope_hit1_lost'])} |"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only IEEE ablations (Check 0, Check A, Check B)")
    ap.add_argument("--collection", default="sc_criminal_cpu")
    ap.add_argument("--skip-retrieval", action="store_true", help="Run Check 0 only (no models loaded)")
    ap.add_argument("--out", default=None, help="Output JSON path (default: <BENCHMARKS_DIR>/ieee_ablations.json)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    settings = get_settings()
    out_path = Path(args.out) if args.out else settings.benchmarks_dir / "ieee_ablations.json"

    report: Dict[str, Any] = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "collection": args.collection,
        "seed": SEED,
        "bootstrap_resamples": N_RESAMPLES,
        "top_k": TOP_K,
        "candidate_pool_size": CANDIDATE_POOL_SIZE,
    }

    print("[check-0] Running SQLite & v2 artifact ground-truth audit...", flush=True)
    report["check_0"] = run_check_0(settings, args.collection)

    if not args.skip_retrieval:
        import torch

        from src.rag_pipeline import IndianLegalRAGPipeline

        torch.set_num_threads(settings.num_threads)
        pipe = IndianLegalRAGPipeline(settings=settings, collection_name=args.collection)
        # Warm-up (loads embedding + reranker models once)
        pipe.retrieve_hybrid(query="warm-up: bail under Section 439 CrPC", top_k=1)

        # Check A: v2 and v3b
        check_a: Dict[str, Any] = {}
        for ds_name, rel_path, exclude_self in (
            ("v2", settings.benchmarks_dir / "v2" / "queries_v2.json", False),
            ("v3b", settings.benchmarks_dir / "v3b" / "citation_queries_v3b.json", True),
        ):
            q_data = read_json(rel_path, None)
            if q_data is None:
                check_a[ds_name] = {"status": "missing", "path": str(rel_path)}
                continue
            print(f"[check-a:{ds_name}] Scanning {len(q_data)} queries (exclude_self={exclude_self})...", flush=True)
            check_a[ds_name] = run_check_a_dataset(pipe, ds_name, q_data, exclude_self=exclude_self)
        report["check_a"] = check_a

        # Check B: Expanded OOS calibration (n = 40 vs loaded v2 n = 150)
        print("[check-b] Scoring 40 out-of-scope queries...", flush=True)
        report["check_b"] = run_check_b(pipe, settings)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    write_json(out_path, report)
    print_markdown_report(report)
    print(f"\n[+] Saved full report to: {out_path} ({report['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
