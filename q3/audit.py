"""
audit.py — Sound Check: Ethical Audit of a Public Audio Dataset
Audits a Common Voice-like dataset for Documentation Debt and Representation Bias.

Usage:
    python audit.py [--csv metadata.csv] [--out_pdf audit_plots.pdf]

If no CSV is provided, generates a synthetic Common Voice-representative metadata
to demonstrate the audit methodology.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import entropy as scipy_entropy


# ---------------------------------------------------------------------------
# Synthetic metadata generation (mirrors documented Common Voice biases)
# ---------------------------------------------------------------------------

GENDERS   = ["male", "female", "other", "prefer_not_to_say"]
AGES      = ["teens", "twenties", "thirties", "forties", "fifties", "sixties", "seventies"]
ACCENTS   = [
    "us", "england", "australia", "canada", "scotland", "india",
    "ireland", "newzealand", "malaysia", "philippines",
    "hongkong", "singapore", "wales", "african", "bermuda"
]
REQUIRED_FIELDS = ["gender", "age", "accent", "duration_s", "up_votes", "down_votes"]


def generate_synthetic_metadata(n: int = 5000, seed: int = 0) -> pd.DataFrame:
    """
    Generates a synthetic Common Voice-like metadata CSV with realistic biases:
      - ~75 % male contributors (documented in Common Voice 13)
      - Age skewed toward twenties/thirties
      - Accent dominantly 'us' / 'england'
      - ~30 % missing age, ~45 % missing accent, ~8 % missing gender
    """
    rng = np.random.default_rng(seed)

    # Gender distribution (reflects ~75 % male in CV 13)
    g_probs = [0.74, 0.19, 0.04, 0.03]
    gender = rng.choice(GENDERS, size=n, p=g_probs)
    gender_mask = rng.random(n) < 0.08        # 8 % missing
    gender = gender.astype(object)
    gender[gender_mask] = np.nan

    # Age distribution (skewed toward 20s–30s)
    a_probs = [0.05, 0.35, 0.30, 0.15, 0.08, 0.05, 0.02]
    age = rng.choice(AGES, size=n, p=a_probs)
    age_mask = rng.random(n) < 0.30           # 30 % missing
    age = age.astype(object)
    age[age_mask] = np.nan

    # Accent distribution (heavily US/England dominated)
    ac_probs_raw = [30, 12, 6, 6, 5, 5, 4, 3, 3, 3, 3, 3, 2, 2, 1]
    ac_probs = np.array(ac_probs_raw, dtype=float)
    ac_probs /= ac_probs.sum()
    accent = rng.choice(ACCENTS, size=n, p=ac_probs)
    accent_mask = rng.random(n) < 0.45        # 45 % missing
    accent = accent.astype(object)
    accent[accent_mask] = np.nan

    # Duration: log-normal, mean ≈ 4.5 s
    duration = np.clip(rng.lognormal(1.5, 0.5, n), 1.0, 30.0)

    # Votes
    up_votes = rng.poisson(3, n)
    down_votes = rng.poisson(0.4, n)

    df = pd.DataFrame({
        "gender": gender,
        "age": age,
        "accent": accent,
        "duration_s": duration,
        "up_votes": up_votes,
        "down_votes": down_votes,
        "client_id": [f"client_{i:05d}" for i in range(n)],
    })
    return df


# ---------------------------------------------------------------------------
# Audit metrics
# ---------------------------------------------------------------------------

def documentation_debt(df: pd.DataFrame, required: list[str]) -> dict:
    """Compute Documentation Debt: fraction of missing values per field."""
    n = len(df)
    debt = {}
    for col in required:
        if col in df.columns:
            missing = df[col].isna().sum()
            debt[col] = {"missing": int(missing), "pct": 100.0 * missing / n}
        else:
            debt[col] = {"missing": n, "pct": 100.0}
    total_cells = n * len(required)
    total_missing = sum(v["missing"] for v in debt.values())
    debt["__overall__"] = {"missing": int(total_missing),
                           "pct": 100.0 * total_missing / total_cells}
    return debt


def representation_bias(df: pd.DataFrame) -> dict:
    """Compute representation bias metrics per demographic dimension."""
    results = {}

    for col in ["gender", "age", "accent"]:
        counts = df[col].dropna().value_counts()
        total  = counts.sum()
        probs  = counts / total

        # Shannon entropy (max = log2(K))
        H = scipy_entropy(probs, base=2)
        K = len(probs)
        H_max = math.log2(K) if K > 1 else 1.0
        evenness = H / H_max          # 1 = perfectly even, 0 = monopoly

        # Dominance ratio: largest group / second-largest
        sorted_p = probs.sort_values(ascending=False).values
        dom_ratio = float(sorted_p[0] / sorted_p[1]) if len(sorted_p) > 1 else float("inf")

        results[col] = {
            "counts": counts.to_dict(),
            "shannon_entropy": round(H, 4),
            "evenness": round(evenness, 4),
            "dominance_ratio": round(dom_ratio, 4),
        }

    # Duration gap by gender
    dur_by_gender = df.groupby("gender")["duration_s"].mean().round(3)
    results["duration_by_gender"] = dur_by_gender.to_dict()

    # Coverage gap: fraction of accent groups with < 1 % share
    accent_counts = df["accent"].dropna().value_counts(normalize=True)
    results["accent_underrepresented"] = int((accent_counts < 0.01).sum())

    return results


def intersectional_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-tabulation of gender × age — reveals intersectional gaps."""
    sub = df.dropna(subset=["gender", "age"])
    ct = pd.crosstab(sub["gender"], sub["age"], normalize="all").round(4) * 100
    return ct


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_audit_plots(df: pd.DataFrame, debt: dict, bias: dict,
                     intersect: pd.DataFrame, out_pdf: str) -> None:
    with PdfPages(out_pdf) as pdf:

        # ---- Page 1: Documentation Debt ----
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Documentation Debt Analysis", fontsize=14, fontweight="bold")

        fields = [k for k in debt if k != "__overall__"]
        pcts   = [debt[k]["pct"] for k in fields]
        colors = ["#e74c3c" if p > 30 else "#f39c12" if p > 10 else "#2ecc71"
                  for p in pcts]
        axes[0].barh(fields, pcts, color=colors)
        axes[0].axvline(x=20, color="red", linestyle="--", alpha=0.6, label="20 % threshold")
        axes[0].set_xlabel("Missing (%)")
        axes[0].set_title("Missing Values per Required Field")
        axes[0].legend()
        for i, p in enumerate(pcts):
            axes[0].text(p + 0.5, i, f"{p:.1f}%", va="center", fontsize=9)

        # Debt score pie
        overall_pct = debt["__overall__"]["pct"]
        axes[1].pie([overall_pct, 100 - overall_pct],
                    labels=["Missing", "Complete"],
                    colors=["#e74c3c", "#2ecc71"],
                    autopct="%1.1f%%", startangle=90)
        axes[1].set_title(f"Overall Documentation Debt\n({overall_pct:.1f}% missing)")
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---- Page 2: Gender & Age Distribution ----
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Representation Bias: Gender & Age", fontsize=14, fontweight="bold")

        g_counts = bias["gender"]["counts"]
        axes[0].bar(g_counts.keys(), g_counts.values(),
                    color=["#3498db", "#e91e8c", "#9b59b6", "#95a5a6"])
        axes[0].set_title(f"Gender Distribution\n(Evenness: {bias['gender']['evenness']:.2f}, "
                          f"Dominance: {bias['gender']['dominance_ratio']:.1f}×)")
        axes[0].set_ylabel("# Clips")
        axes[0].tick_params(axis="x", rotation=15)

        a_counts = bias["age"]["counts"]
        age_order = [a for a in AGES if a in a_counts]
        vals = [a_counts.get(a, 0) for a in age_order]
        axes[1].bar(age_order, vals, color=plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(age_order))))
        axes[1].set_title(f"Age Distribution\n(Evenness: {bias['age']['evenness']:.2f})")
        axes[1].set_ylabel("# Clips")
        axes[1].tick_params(axis="x", rotation=30)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---- Page 3: Accent Distribution ----
        fig, ax = plt.subplots(figsize=(12, 5))
        fig.suptitle("Representation Bias: Accent / Dialect Coverage", fontsize=14,
                     fontweight="bold")

        ac_counts = bias["accent"]["counts"]
        accents = sorted(ac_counts, key=ac_counts.get, reverse=True)
        vals = [ac_counts[a] for a in accents]
        total = sum(vals)
        colors_ac = ["#e74c3c" if v / total < 0.01 else "#3498db" for v in vals]
        ax.bar(accents, vals, color=colors_ac)
        ax.axhline(y=total * 0.01, color="red", linestyle="--", alpha=0.7,
                   label="1 % threshold (under-represented)")
        ax.set_title(f"Accent Distribution  "
                     f"(Evenness: {bias['accent']['evenness']:.2f}, "
                     f"{bias['accent_underrepresented']} groups < 1%)")
        ax.set_ylabel("# Clips")
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---- Page 4: Intersectional Bias (gender × age) ----
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.suptitle("Intersectional Bias: Gender × Age (%  of dataset)",
                     fontsize=14, fontweight="bold")

        im = ax.imshow(intersect.values, aspect="auto", cmap="YlOrRd")
        ax.set_xticks(range(intersect.shape[1]))
        ax.set_xticklabels(intersect.columns, rotation=30)
        ax.set_yticks(range(intersect.shape[0]))
        ax.set_yticklabels(intersect.index)
        for i in range(intersect.shape[0]):
            for j in range(intersect.shape[1]):
                ax.text(j, i, f"{intersect.values[i, j]:.1f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if intersect.values[i, j] > 5 else "black")
        plt.colorbar(im, ax=ax, label="% of dataset")
        ax.set_title("Each cell = % of total clips")
        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # ---- Page 5: Duration fairness & Bias severity summary ----
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        fig.suptitle("Audio Hours & Bias Severity Summary", fontsize=14, fontweight="bold")

        # Hours by gender
        dur = bias["duration_by_gender"]
        genders_d = list(dur.keys())
        hours_d   = [dur[g] for g in genders_d]
        axes[0].bar(genders_d, hours_d, color=["#3498db", "#e91e8c", "#9b59b6", "#95a5a6"])
        axes[0].set_ylabel("Mean clip duration (s)")
        axes[0].set_title("Mean Duration by Gender")
        axes[0].tick_params(axis="x", rotation=15)

        # Radar / bar chart of bias severity
        dims   = ["Gender\nEvenness", "Age\nEvenness", "Accent\nEvenness", "Data\nCompleteness"]
        scores = [
            bias["gender"]["evenness"],
            bias["age"]["evenness"],
            bias["accent"]["evenness"],
            1.0 - debt["__overall__"]["pct"] / 100.0,
        ]
        threshold = [0.8] * 4
        bar_colors = ["#2ecc71" if s >= 0.8 else "#e74c3c" for s in scores]
        bars = axes[1].bar(dims, scores, color=bar_colors, zorder=3)
        axes[1].plot(dims, threshold, "r--", label="Target ≥ 0.8", zorder=4)
        axes[1].set_ylim(0, 1.1)
        axes[1].set_ylabel("Score (0–1)")
        axes[1].set_title("Bias Severity Scorecard")
        axes[1].legend()
        for bar, s in zip(bars, scores):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                         f"{s:.2f}", ha="center", va="bottom", fontsize=10)

        plt.tight_layout()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    print(f"[audit] Saved {out_pdf}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",     default=None,
                        help="Path to Common Voice metadata CSV (auto-generated if omitted)")
    parser.add_argument("--n",       type=int, default=5000,
                        help="Rows to generate if --csv omitted")
    parser.add_argument("--out_pdf", default="audit_plots.pdf")
    parser.add_argument("--out_json",default="audit_results.json")
    args = parser.parse_args()

    # Load or generate metadata
    if args.csv and Path(args.csv).exists():
        df = pd.read_csv(args.csv)
        print(f"[audit] Loaded {len(df)} rows from {args.csv}")
    else:
        print(f"[audit] No CSV provided — generating synthetic Common Voice metadata ({args.n} rows)")
        df = generate_synthetic_metadata(args.n)

    print("[audit] Computing documentation debt …")
    debt = documentation_debt(df, REQUIRED_FIELDS)

    print("[audit] Computing representation bias …")
    bias = representation_bias(df)

    print("[audit] Computing intersectional bias …")
    intersect = intersectional_bias(df)

    # Summary to stdout
    print("\n===== DOCUMENTATION DEBT =====")
    for field, v in debt.items():
        if field != "__overall__":
            flag = " ⚠" if v["pct"] > 20 else ""
            print(f"  {field:20s}: {v['pct']:5.1f}% missing{flag}")
    print(f"  {'OVERALL':20s}: {debt['__overall__']['pct']:.1f}% missing")

    print("\n===== REPRESENTATION BIAS =====")
    for dim in ["gender", "age", "accent"]:
        ev = bias[dim]["evenness"]
        dr = bias[dim]["dominance_ratio"]
        flag = " ⚠" if ev < 0.7 else ""
        print(f"  {dim:10s}: evenness={ev:.3f}, dominance_ratio={dr:.2f}×{flag}")

    print(f"\n  Accent groups < 1%: {bias['accent_underrepresented']}")

    # Save JSON
    out = {"documentation_debt": debt, "representation_bias": bias}
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n[audit] JSON results saved to {args.out_json}")

    # Make plots
    make_audit_plots(df, debt, bias, intersect, args.out_pdf)


if __name__ == "__main__":
    main()
