"""Generate publication-grade IEEE evaluation figures directly from README.md.

Reads all verified v2, v3b, 2024 Statutory Concordance ablation, and Expanded OOS
Refusal Calibration metrics straight from README.md (zero hardcoded metric values,
zero torch/DB/server dependencies; uses only matplotlib, numpy, and stdlib).

Outputs (both 300 DPI .png and vector .pdf) to docs/images/:
  - fig_retrieval_gap.{png,pdf}
  - fig_concordance_ablation.{png,pdf}
  - fig_oos_calibration.{png,pdf}
"""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
OUT_DIR = ROOT / "docs" / "images"

# Colorblind-safe Okabe-Ito palette
OKABE_BLUE = "#0072B2"
OKABE_SKY = "#56B4E9"
OKABE_GREEN = "#009E73"
OKABE_VERMILLION = "#D55E00"
OKABE_ORANGE = "#E69F00"
OKABE_PURPLE = "#CC79A7"
OKABE_GRAY = "#6C757D"
CHARCOAL = "#222222"
GRID_COLOR = "#E2E8F0"

CONFIG_ORDER = [
    "Dense",
    "BM25",
    "Hybrid RRF",
    "Full funnel",
    "Full without authority prior",
]

CONFIG_SHORT = {
    "Dense": "Dense",
    "BM25": "BM25",
    "Hybrid RRF": "Hybrid\nRRF",
    "Full funnel": "Full\nfunnel",
    "Full without authority prior": "Full w/o\nprior",
}


def setup_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.7,
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "grid.alpha": 1.0,
            "axes.axisbelow": True,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.95,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _r1(val: float) -> str:
    """Round half-up to 1 decimal place (matches IEEE paper rounding)."""
    return f"{Decimal(str(val)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP):+.1f}"


def _save_both(fig: plt.Figure, stem: str) -> List[Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.06)
        saved.append(out)
    plt.close(fig)
    return saved


def _section_between(text: str, start_marker: str, end_marker: str) -> str:
    start = text.find(start_marker)
    if start == -1:
        raise ValueError(f"Could not find start marker in README.md: {start_marker!r}")
    end = text.find(end_marker, start + len(start_marker))
    if end == -1:
        raise ValueError(f"Could not find end marker in README.md: {end_marker!r}")
    return text[start:end]


def _parse_main_table(section: str) -> Dict[str, Dict[str, float]]:
    """Parse Markdown retrieval tables containing Hit@1/3/5/10, MRR@10 [CI], nDCG@10."""
    pattern = re.compile(
        r"^\|\s*([^|]+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*"
        r"\|\s*([\d.]+)\s*\[([\d.]+),\s*([\d.]+)\]\s*\|\s*([\d.]+)\s*\|",
        re.MULTILINE,
    )
    rows: Dict[str, Dict[str, float]] = {}
    for m in pattern.finditer(section):
        name = m.group(1).strip()
        rows[name] = {
            "hit1": float(m.group(2)),
            "hit3": float(m.group(3)),
            "hit5": float(m.group(4)),
            "hit10": float(m.group(5)),
            "mrr10": float(m.group(6)),
            "ci_lo": float(m.group(7)),
            "ci_hi": float(m.group(8)),
            "ndcg10": float(m.group(9)),
        }
    return rows


def parse_readme(readme_text: str) -> dict:
    # --- v2 main table & query-type breakdown ---
    v2_sec = _section_between(readme_text, "**Benchmark v2**", "**Benchmark v3 (held-out citations)**")
    v2_main = _parse_main_table(v2_sec)
    assert set(CONFIG_ORDER).issubset(v2_main), f"Missing v2 configs: {set(CONFIG_ORDER) - set(v2_main)}"

    qtype_pattern = re.compile(
        r"-\s+\*\*([^:*]+):\*\*\s+`fact_pattern`\s*\([^)]*?Hit@5\s+`([\d.]+)`[^)]*?MRR@10\s+`([\d.]+)`[^)]*?\)"
        r"\s*\|\s*`legal_issue`\s*\([^)]*?Hit@5\s+`([\d.]+)`[^)]*?MRR@10\s+`([\d.]+)`[^)]*?\)"
    )
    v2_qtype: Dict[str, Dict[str, float]] = {}
    for m in qtype_pattern.finditer(v2_sec):
        v2_qtype[m.group(1).strip()] = {
            "fact_hit5": float(m.group(2)),
            "fact_mrr10": float(m.group(3)),
            "legal_hit5": float(m.group(4)),
            "legal_mrr10": float(m.group(5)),
        }
    assert set(CONFIG_ORDER).issubset(v2_qtype), f"Missing v2 query-type rows: {set(CONFIG_ORDER) - set(v2_qtype)}"

    # --- v3b main table ---
    v3b_sec = _section_between(readme_text, "**Benchmark v3b**", "### 2024 Statutory Concordance Ablation")
    v3b_main = _parse_main_table(v3b_sec)
    assert set(CONFIG_ORDER).issubset(v3b_main), f"Missing v3b configs: {set(CONFIG_ORDER) - set(v3b_main)}"

    # --- Concordance ablation (v2 & v3b) ---
    conc_sec = _section_between(
        readme_text,
        "### 2024 Statutory Concordance Ablation",
        "### Expanded Out-of-Scope (OOS) Refusal Calibration",
    )
    conc_v2_sec = _section_between(conc_sec, "**v2 (`n = 19`", "**v3b (`n = 23`")
    conc_v3b_sec = conc_sec[conc_sec.find("**v3b (`n = 23`") :]
    conc_v2 = _parse_main_table(conc_v2_sec)
    conc_v3b = _parse_main_table(conc_v3b_sec)

    expected_conds = {
        "Original old-code (OFF)",
        "Rewritten BNS/BNSS/BSA (OFF)",
        "Rewritten BNS/BNSS/BSA (ON)",
    }
    assert expected_conds.issubset(conc_v2), f"Missing concordance v2 conditions: {expected_conds - set(conc_v2)}"
    assert expected_conds.issubset(conc_v3b), f"Missing concordance v3b conditions: {expected_conds - set(conc_v3b)}"

    delta_re = re.compile(
        r"Paired delta \(ON\s*[−-]\s*OFF,\s*95% CI\):\*\*\s*Hit@10\s*`([+-]?[\d.]+)\s*\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]`"
    )
    m_v2_d = delta_re.search(conc_v2_sec)
    m_v3b_d = delta_re.search(conc_v3b_sec)
    assert m_v2_d and m_v3b_d, "Could not parse paired Hit@10 deltas for Concordance ablation"

    # --- Expanded OOS calibration ---
    oos_sec = _section_between(
        readme_text,
        "### Expanded Out-of-Scope (OOS) Refusal Calibration",
        "The web UI has an **Evaluation** page",
    )

    def _grab(pattern: str) -> Tuple[str, ...]:
        m = re.search(pattern, oos_sec)
        if not m:
            raise ValueError(f"Could not match pattern in OOS section: {pattern}")
        return m.groups()

    quartile_pattern = re.compile(
        r"^\|\s*([^|]+?)\s*\|\s*(\d+)\s*\|\s*`([\d.]+)`\s*\|\s*`([\d.]+)`\s*"
        r"\|\s*`([\d.]+)`\s*\|\s*`([\d.]+)`\s*\|\s*`([\d.]+)`\s*\|\s*`([\d.]+)`\s*\|",
        re.MULTILINE,
    )
    quartiles: Dict[str, Dict[str, float]] = {}
    for m in quartile_pattern.finditer(oos_sec):
        quartiles[m.group(1).strip()] = {
            "n": int(m.group(2)),
            "min": float(m.group(3)),
            "p25": float(m.group(4)),
            "median": float(m.group(5)),
            "mean": float(m.group(6)),
            "p75": float(m.group(7)),
            "max": float(m.group(8)),
        }
    expected_subsets = {
        "In-scope (v2)",
        "All OOS",
        "OOS: Indian civil/non-criminal",
        "OOS: Foreign / non-legal",
        "Foreign law only",
        "Non-legal only",
    }
    assert expected_subsets.issubset(quartiles), f"Missing OOS quartile rows: {expected_subsets - set(quartiles)}"

    auroc_all, auroc_ind, auroc_fgn = map(
        float,
        _grab(
            r"In-scope vs\. All OOS \(`n = 40`\):\s*`([\d.]+)`\s*\|\s*"
            r"vs\. Indian civil/non-criminal \(`n = 29`\):\s*`([\d.]+)`\s*\|\s*"
            r"vs\. Foreign / non-legal \(`n = 11`\):\s*`([\d.]+)`"
        ),
    )

    sweep_pattern = re.compile(
        r"^\|\s*`([\d.]+)`\s*\|\s*\d+/\d+\s*\(([\d.]+)\)\s*\|\s*\d+/\d+\s*\(([\d.]+)\)\s*"
        r"\|\s*\d+/\d+\s*\(([\d.]+)\)\s*\|\s*\d+/\d+\s*\(([\d.]+)\)\s*\|\s*\d+/\d+\s*\(([\d.]+)\)\s*\|",
        re.MULTILINE,
    )
    sweep_rows = []
    for m in sweep_pattern.finditer(oos_sec):
        sweep_rows.append(
            {
                "threshold": float(m.group(1)),
                "all_oos": float(m.group(2)),
                "indian_non_crim": float(m.group(3)),
                "foreign_non_legal": float(m.group(4)),
                "inscope_false_refusal": float(m.group(5)),
                "inscope_hit1_lost": float(m.group(6)),
            }
        )
    assert len(sweep_rows) == 10, f"Expected 10 threshold sweep rows, parsed {len(sweep_rows)}"

    return {
        "v2_main": v2_main,
        "v2_qtype": v2_qtype,
        "v3b_main": v3b_main,
        "conc_v2": conc_v2,
        "conc_v3b": conc_v3b,
        "conc_v2_hit10_delta": tuple(float(x) for x in m_v2_d.groups()),
        "conc_v3b_hit10_delta": tuple(float(x) for x in m_v3b_d.groups()),
        "oos_quartiles": quartiles,
        "oos_auroc": {
            "all_oos": auroc_all,
            "indian": auroc_ind,
            "foreign_nonlegal": auroc_fgn,
        },
        "oos_sweep": sweep_rows,
    }


def make_fig_retrieval_gap(data: dict) -> List[Path]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 3.15))
    x = np.arange(len(CONFIG_ORDER))
    w = 0.37

    # --- Panel (a): Synthetic v2 vs Real v3b MRR@10 with 95% CI ---
    v2_mrr = np.array([data["v2_main"][c]["mrr10"] for c in CONFIG_ORDER])
    v2_err = np.array(
        [
            [data["v2_main"][c]["mrr10"] - data["v2_main"][c]["ci_lo"] for c in CONFIG_ORDER],
            [data["v2_main"][c]["ci_hi"] - data["v2_main"][c]["mrr10"] for c in CONFIG_ORDER],
        ]
    )
    v3_mrr = np.array([data["v3b_main"][c]["mrr10"] for c in CONFIG_ORDER])
    v3_err = np.array(
        [
            [data["v3b_main"][c]["mrr10"] - data["v3b_main"][c]["ci_lo"] for c in CONFIG_ORDER],
            [data["v3b_main"][c]["ci_hi"] - data["v3b_main"][c]["mrr10"] for c in CONFIG_ORDER],
        ]
    )

    err_kw = {"ecolor": CHARCOAL, "elinewidth": 0.8, "capsize": 2.1, "capthick": 0.8}
    b1 = ax1.bar(
        x - w / 2,
        v2_mrr,
        width=w * 0.94,
        color=OKABE_BLUE,
        edgecolor="white",
        linewidth=0.4,
        label="Synthetic v2 (n=150)",
        yerr=v2_err,
        error_kw=err_kw,
    )
    b2 = ax1.bar(
        x + w / 2,
        v3_mrr,
        width=w * 0.94,
        color=OKABE_VERMILLION,
        edgecolor="white",
        linewidth=0.4,
        label="Real citation v3b (n=150, excl. self)",
        yerr=v3_err,
        error_kw=err_kw,
    )

    for i, bar in enumerate(b1):
        top = data["v2_main"][CONFIG_ORDER[i]]["ci_hi"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.020,
            f"{v2_mrr[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color=OKABE_BLUE,
            fontweight="bold",
        )
    for i, bar in enumerate(b2):
        top = data["v3b_main"][CONFIG_ORDER[i]]["ci_hi"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            top + 0.020,
            f"{v3_mrr[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color=OKABE_VERMILLION,
            fontweight="bold",
        )

    # Highlight synthetic -> real drop on Full funnel (zero overlap with legend above axis)
    ff_idx = CONFIG_ORDER.index("Full funnel")
    ff_drop = v2_mrr[ff_idx] - v3_mrr[ff_idx]
    ff_pct = 100.0 * ff_drop / v2_mrr[ff_idx]
    ax1.annotate(
        f"−{ff_drop:.2f} (−{ff_pct:.0f}%)",
        xy=(ff_idx + w / 2, data["v3b_main"]["Full funnel"]["ci_hi"] + 0.088),
        xytext=(ff_idx + 0.28, 0.775),
        ha="center",
        va="bottom",
        fontsize=5.8,
        color=CHARCOAL,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#FFF7ED", "edgecolor": OKABE_VERMILLION, "linewidth": 0.65},
        arrowprops={"arrowstyle": "->", "color": OKABE_VERMILLION, "lw": 0.8, "shrinkA": 2, "shrinkB": 2},
    )

    ax1.set_title("(a) MRR@10: Synthetic vs. Real Citations", pad=22)
    ax1.set_ylabel("MRR@10 (95% bootstrap CI)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([CONFIG_SHORT[c] for c in CONFIG_ORDER])
    ax1.set_ylim(0, 0.89)
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax1.grid(axis="x", visible=False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        fontsize=5.8,
        handlelength=1.1,
        columnspacing=0.9,
        borderpad=0.28,
    )
    _despine(ax1)

    # --- Panel (b): v2 Hit@5 split by query type ---
    fact_h5 = np.array([data["v2_qtype"][c]["fact_hit5"] for c in CONFIG_ORDER])
    legal_h5 = np.array([data["v2_qtype"][c]["legal_hit5"] for c in CONFIG_ORDER])

    bf = ax2.bar(
        x - w / 2,
        fact_h5,
        width=w * 0.94,
        color=OKABE_SKY,
        edgecolor="white",
        linewidth=0.4,
        label="Fact pattern (n=50)",
    )
    bl = ax2.bar(
        x + w / 2,
        legal_h5,
        width=w * 0.94,
        color=OKABE_GREEN,
        edgecolor="white",
        linewidth=0.4,
        label="Legal issue (n=100)",
    )

    for i, bar in enumerate(bf):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            fact_h5[i] + 0.017,
            f"{fact_h5[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#0B5E86",
            fontweight="bold",
        )
    for i, bar in enumerate(bl):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            legal_h5[i] + 0.017,
            f"{legal_h5[i]:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#006B4E",
            fontweight="bold",
        )

    # Callouts clearly above bars, zero overlap with legend above axis
    bm25_idx = CONFIG_ORDER.index("BM25")
    ax2.annotate(
        "BM25 lexical peak",
        xy=(bm25_idx - w / 2, fact_h5[bm25_idx] + 0.068),
        xytext=(bm25_idx - 0.10, 1.015),
        ha="center",
        va="bottom",
        fontsize=5.7,
        color="#0B5E86",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": OKABE_SKY, "lw": 0.8},
    )
    fwp_idx = CONFIG_ORDER.index("Full without authority prior")
    ax2.annotate(
        "Reranker peak",
        xy=(fwp_idx + w / 2, legal_h5[fwp_idx] + 0.068),
        xytext=(fwp_idx - 0.25, 0.90),
        ha="center",
        va="bottom",
        fontsize=5.7,
        color="#006B4E",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": OKABE_GREEN, "lw": 0.8},
    )

    ax2.set_title("(b) v2 Hit@5 by Query Type", pad=22)
    ax2.set_ylabel("Hit@5")
    ax2.set_xticks(x)
    ax2.set_xticklabels([CONFIG_SHORT[c] for c in CONFIG_ORDER])
    ax2.set_ylim(0, 1.12)
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax2.grid(axis="x", visible=False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        fontsize=5.8,
        handlelength=1.1,
        columnspacing=1.0,
        borderpad=0.28,
    )
    _despine(ax2)

    fig.subplots_adjust(wspace=0.24, top=0.82)
    return _save_both(fig, "fig_retrieval_gap")


def make_fig_concordance_ablation(data: dict) -> List[Path]:
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.95), sharey=True)

    conds = [
        ("Original old-code (OFF)", "Original old-code (OFF)", OKABE_GRAY),
        ("Rewritten BNS/BNSS/BSA (OFF)", "Rewritten 2024 code (OFF)", OKABE_VERMILLION),
        ("Rewritten BNS/BNSS/BSA (ON)", "Rewritten 2024 code (ON)", OKABE_GREEN),
    ]
    metrics = [("hit10", "Hit@10"), ("ndcg10", "nDCG@10")]
    x = np.arange(len(metrics))
    w = 0.25
    offsets = [-w, 0.0, w]

    panels = [
        (axes[0], data["conc_v2"], "(a) v2 Rewrites (n = 19)", data["conc_v2_hit10_delta"], False),
        (axes[1], data["conc_v3b"], "(b) v3b Rewrites, excl. self (n = 23)", data["conc_v3b_hit10_delta"], True),
    ]

    for ax, rows, title, hit10_delta, is_sig in panels:
        for (key, label, color), off in zip(conds, offsets):
            vals = [rows[key][m_key] for m_key, _ in metrics]
            bars = ax.bar(
                x + off,
                vals,
                width=w * 0.92,
                color=color,
                edgecolor="white",
                linewidth=0.45,
                label=label,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 0.018,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    color=CHARCOAL,
                    fontweight="bold" if key.endswith("(ON)") else "normal",
                )

        # Bracket showing OFF -> ON Hit@10 recovery
        d_val, d_lo, d_hi = hit10_delta
        off_val = rows["Rewritten BNS/BNSS/BSA (OFF)"]["hit10"]
        on_val = rows["Rewritten BNS/BNSS/BSA (ON)"]["hit10"]
        bx1, bx2 = x[0] + offsets[1], x[0] + offsets[2]
        by = max(off_val, on_val) + 0.085
        bh = 0.025
        ax.plot([bx1, bx1, bx2, bx2], [by, by + bh, by + bh, by], color=OKABE_GREEN, lw=1.0)
        star = "*" if is_sig else ""
        bracket_lbl = f"{_r1(d_val * 100)} pp{star}\n95% CI [{_r1(d_lo * 100)}, {_r1(d_hi * 100)}]"
        if not is_sig:
            bracket_lbl = f"{_r1(d_val * 100)} pp\n(recovers {on_val:.3f})"
        ax.text(
            (bx1 + bx2) / 2,
            by + bh + 0.015,
            bracket_lbl,
            ha="center",
            va="bottom",
            fontsize=5.9,
            color="#006B4E",
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "#ECFDF5",
                "edgecolor": OKABE_GREEN,
                "linewidth": 0.6,
            },
        )

        ax.set_title(title, pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels([m_lbl for _, m_lbl in metrics])
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
        ax.grid(axis="x", visible=False)
        _despine(ax)

    axes[0].set_ylabel("Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=3,
        fontsize=6.7,
        handlelength=1.4,
        columnspacing=1.2,
    )
    fig.text(
        0.5,
        -0.02,
        "*Statistically significant paired bootstrap gain (95% CI excludes zero; 1,000 resamples, seed 42).",
        ha="center",
        va="top",
        fontsize=6.0,
        color="#555555",
        style="italic",
    )
    fig.subplots_adjust(wspace=0.10, top=0.83)
    return _save_both(fig, "fig_concordance_ablation")


def make_fig_oos_calibration(data: dict) -> List[Path]:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.35, 3.35), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # --- Panel (a): Threshold sweep ---
    sweep = data["oos_sweep"]
    t = [r["threshold"] for r in sweep]

    series = [
        ("foreign_non_legal", "Foreign / non-legal (n=11)", OKABE_GREEN, "-", "^"),
        ("all_oos", "All OOS (n=40)", OKABE_BLUE, "-", "o"),
        ("indian_non_crim", "Indian non-criminal (n=29)", OKABE_SKY, "-", "s"),
        ("inscope_false_refusal", "In-scope false refusal (n=150)", OKABE_VERMILLION, "--", "D"),
        ("inscope_hit1_lost", "In-scope Hit@1 lost (n=66)", OKABE_PURPLE, ":", "x"),
    ]
    for key, label, color, ls, marker in series:
        y = [r[key] for r in sweep]
        ax1.plot(
            t,
            y,
            label=label,
            color=color,
            linestyle=ls,
            marker=marker,
            markersize=3.6,
            linewidth=1.35,
            markeredgewidth=0.9,
        )

    # Vertical gate lines with non-overlapping labels
    ax1.axvline(0.02, color="#334155", linestyle="--", linewidth=0.8, alpha=0.75)
    ax1.axvline(0.10, color="#64748B", linestyle=":", linewidth=0.9, alpha=0.85)
    ax1.text(0.02, 1.015, "0.02 gate", fontsize=5.3, color="#334155", va="bottom", ha="left")
    ax1.text(0.145, 0.99, "0.10\ndefault", fontsize=5.3, color="#475569", va="top", ha="left")

    ax1.set_title("(a) Refusal Rate vs. Relevance Threshold", pad=12)
    ax1.set_xlabel("MIN_RELEVANCE threshold")
    ax1.set_ylabel("Fraction refused / lost")
    ax1.set_xlim(0.0, 0.93)
    ax1.set_ylim(-0.02, 1.07)
    ax1.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    # Place legend cleanly below Panel (a) so zero curves are obscured
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=2,
        fontsize=5.5,
        handlelength=1.6,
        columnspacing=0.9,
        borderpad=0.3,
        labelspacing=0.28,
    )
    _despine(ax1)

    # --- Panel (b): Full IQR (p25-p75), min-max whiskers, median & mean ---
    q = data["oos_quartiles"]
    auroc = data["oos_auroc"]
    groups = [
        (q["In-scope (v2)"], "In-scope v2\n(n=150)", OKABE_BLUE),
        (q["OOS: Indian civil/non-criminal"], "Indian civil /\nnon-crim (n=29)", OKABE_SKY),
        (q["Foreign law only"], "Foreign law\n(n=6)", OKABE_ORANGE),
        (q["Non-legal only"], "Non-legal\n(n=5)", OKABE_GREEN),
    ]
    y_pos = np.arange(len(groups))[::-1]
    box_h = 0.34
    cap_h = 0.14

    for y, (info, _short_lbl, color) in zip(y_pos, groups):
        mn, p25, med, mean, p75, mx = (
            info["min"],
            info["p25"],
            info["median"],
            info["mean"],
            info["p75"],
            info["max"],
        )

        # Min-max whisker line + end caps
        ax2.plot([mn, mx], [y, y], color=color, linewidth=1.15, alpha=0.85, zorder=2)
        ax2.plot([mn, mn], [y - cap_h, y + cap_h], color=color, linewidth=1.15, zorder=2)
        ax2.plot([mx, mx], [y - cap_h, y + cap_h], color=color, linewidth=1.15, zorder=2)

        # IQR filled box (p25 to p75); ensure tiny visible sliver for ultra-narrow non-legal IQR
        iqr_w = max(p75 - p25, 0.008)
        rect = plt.Rectangle(
            (p25, y - box_h / 2),
            iqr_w,
            box_h,
            facecolor=color,
            edgecolor=CHARCOAL,
            linewidth=0.65,
            alpha=0.50,
            zorder=3,
        )
        ax2.add_patch(rect)

        # Median marker (crisp vertical line + dot)
        ax2.plot([med, med], [y - box_h / 2, y + box_h / 2], color=CHARCOAL, linewidth=1.6, zorder=4)
        ax2.scatter([med], [y], color=CHARCOAL, edgecolor="white", marker="o", s=24, linewidths=0.4, zorder=5)

        # Mean diamond
        ax2.scatter(
            [mean],
            [y],
            color="white",
            edgecolor=OKABE_VERMILLION,
            marker="D",
            s=26,
            linewidths=1.1,
            zorder=6,
        )

        # Clean median annotation below each row
        med_fmt = f"med {med:.3f}" if med >= 0.001 else f"med {med:.4f}"
        med_ha = "right" if med > 0.85 else "left"
        med_x = mx if med > 0.85 else max(p25, 0.0)
        ax2.text(med_x, y - 0.25, med_fmt, fontsize=5.3, color=CHARCOAL, ha=med_ha, va="top")

        # Annotate max on rows where the upper tail is diagnostically meaningful
        if _short_lbl.startswith("Indian civil") or _short_lbl.startswith("Foreign law") or _short_lbl.startswith("Non-legal"):
            mx_ha = "right" if mx > 0.88 else "left"
            ax2.text(mx, y + 0.21, f"max {mx:.3f}", fontsize=5.2, color="#333333", ha=mx_ha, va="bottom")

    # Active gate reference line
    ax2.axvline(0.02, color="#334155", linestyle="--", linewidth=0.8, alpha=0.65, zorder=1)

    # AUROC summary callout box placed in empty lower-right quadrant
    auroc_text = (
        "AUROC (vs. in-scope)\n"
        f"All OOS (n=40): {auroc['all_oos']:.3f}\n"
        f"Indian civil (n=29): {auroc['indian']:.3f}\n"
        f"Foreign/non-legal (n=11): {auroc['foreign_nonlegal']:.3f}"
    )
    ax2.text(
        0.97,
        0.19,
        auroc_text,
        transform=ax2.transAxes,
        ha="right",
        va="center",
        fontsize=5.5,
        color=CHARCOAL,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1", "linewidth": 0.7},
    )

    # Marker legend cleanly below Panel (b)
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=OKABE_BLUE, edgecolor=CHARCOAL, alpha=0.50, linewidth=0.65, label="IQR (p25–p75)"),
        plt.Line2D([0], [0], color=OKABE_BLUE, linewidth=1.15, marker="|", markersize=6.5, label="min–max"),
        plt.Line2D([0], [0], marker="o", color=CHARCOAL, markersize=4.2, linewidth=1.2, label="Median"),
        plt.Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=OKABE_VERMILLION,
            markeredgewidth=1.05,
            markersize=4.2,
            label="Mean",
        ),
    ]
    ax2.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        fontsize=5.4,
        ncol=2,
        handlelength=1.4,
        columnspacing=1.0,
        borderpad=0.3,
        labelspacing=0.28,
    )

    ax2.set_title("(b) best_relevance Spread & AUROC", pad=12)
    ax2.set_xlabel("Reranker best_relevance score")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([g[1] for g in groups], fontsize=6.4)
    ax2.set_xlim(-0.04, 1.05)
    ax2.set_ylim(-0.58, len(groups) - 0.30)
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax2.grid(axis="y", visible=False)
    _despine(ax2)

    fig.subplots_adjust(wspace=0.42, bottom=0.26)
    return _save_both(fig, "fig_oos_calibration")


def main() -> None:
    if not README_PATH.exists():
        raise FileNotFoundError(f"README.md not found at {README_PATH}")

    setup_ieee_style()
    readme_text = README_PATH.read_text(encoding="utf-8")
    data = parse_readme(readme_text)

    outputs: List[Path] = []
    outputs.extend(make_fig_retrieval_gap(data))
    outputs.extend(make_fig_concordance_ablation(data))
    outputs.extend(make_fig_oos_calibration(data))

    print("Generated IEEE figures from README.md:")
    for path in outputs:
        print(f"  - {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
