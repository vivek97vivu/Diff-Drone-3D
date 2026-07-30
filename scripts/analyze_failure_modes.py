#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))

"""textanalysistext

textper-episode CSVtext, textepisodetext:
- text (Success): reached_target=1 text collision=0 text
- collision (Collision): text collision=1
- text (Stagnation): textcollision, text, progress < 20%
- text (Timeout): textcollision, text, progress >= 20%

text: text(CSV) + text(PNG)
"""

import os
import glob
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path

# ── comment ────────────────────────────────────────────────────
BASE_DIR = Path("viz_results/thesis_eval")
OUTPUT_DIR = Path("docs/text/thesis/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# commentanalysiscommentExperiment
EXPERIMENTS = {
    "exp01_baseline_mse": "Baseline",
    "exp17_goal_reaching": "GoalLoss-Only",
    "exp22_grad_clip_only": "GradClip-Only",
    "exp21_grad_clip_goal": "GCGL",
}

SEEDS = [0, 42, 123, 456, 789]
STAGNATION_THRESHOLD = 20.0  # progress_pct < 20% => stagnation

# ── comment ────────────────────────────────────────────────────
import subprocess as _sp
_fc_out = _sp.run(["fc-list", ":lang=zh", "family"], capture_output=True, text=True).stdout
_found_font = None
for _candidate in ["Noto Sans CJK JP", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "SimHei"]:
    if _candidate in _fc_out:
        _found_font = _candidate
        break
if _found_font:
    plt.rcParams["font.family"] = _found_font
    print(f"text: {_found_font}")
else:
    print("Warning: text, text")
plt.rcParams["axes.unicode_minus"] = False


def classify_episode(csv_path: str) -> dict:
    """textepisode CSVtext

    text:
    - reached: episodetext reached_target==1 (text4.21/4.22)
    - progress: textdistance max(progress_pct) (text4.25)
    """
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return None

    has_collision = df["collision"].any()
    # comment: commentreached (comment4.21)
    reached = (df["reached_target"] == 1).any() if "reached_target" in df.columns else False
    # comment: comment (comment4.25: commentmin_t d_i^t)
    best_progress = df["progress_pct"].max() if "progress_pct" in df.columns else 0.0
    final_dist = df["dist_to_target"].min() if "dist_to_target" in df.columns else 999.0
    avg_speed = df["speed"].mean() if "speed" in df.columns else 0.0
    min_obs_dist = df["dist_to_obs"].min() if "dist_to_obs" in df.columns else 999.0

    # comment
    if reached and not has_collision:
        category = "text"
    elif has_collision:
        category = "collision"
    elif best_progress < STAGNATION_THRESHOLD:
        category = "text"
    else:
        category = "text"

    return {
        "category": category,
        "has_collision": has_collision,
        "reached": reached,
        "best_progress": best_progress,
        "final_dist": final_dist,
        "avg_speed": avg_speed,
        "min_obs_dist": min_obs_dist,
    }


def analyze_experiment(exp_name: str) -> pd.DataFrame:
    """analysistextExperimenttextseedtextepisode"""
    records = []
    for seed in SEEDS:
        seed_dir = BASE_DIR / exp_name / f"seed{seed}"
        if not seed_dir.exists():
            continue
        csvs = sorted(glob.glob(str(seed_dir / "episode_*_log.csv")))
        for csv_path in csvs:
            ep_num = int(Path(csv_path).stem.split("_")[1])
            result = classify_episode(csv_path)
            if result is None:
                continue
            result["experiment"] = exp_name
            result["seed"] = seed
            result["episode"] = ep_num
            records.append(result)
    return pd.DataFrame(records)


def main():
    print("=" * 60)
    print("  textanalysis")
    print("=" * 60)

    all_results = []
    for exp_name, display_name in EXPERIMENTS.items():
        print(f"\n[analysis] {display_name} ({exp_name})")
        df = analyze_experiment(exp_name)
        if df.empty:
            print(f"  Warning: text")
            continue
        df["display_name"] = display_name
        all_results.append(df)

        # commentexperimentcomment
        counts = df["category"].value_counts()
        total = len(df)
        for cat in ["text", "collision", "text", "text"]:
            n = counts.get(cat, 0)
            print(f"  {cat}: {n}/{total} ({n / total * 100:.1f}%)")

    if not all_results:
        print("ERROR: text")
        return

    all_df = pd.concat(all_results, ignore_index=True)

    # ── comment ────────────────────────────────────────────────
    summary_rows = []
    for exp_name, display_name in EXPERIMENTS.items():
        exp_df = all_df[all_df["experiment"] == exp_name]
        if exp_df.empty:
            continue
        total = len(exp_df)
        counts = exp_df["category"].value_counts()
        row = {
            "Experiment": display_name,
            "textepisodetext": total,
            "text": counts.get("text", 0),
            "collision": counts.get("collision", 0),
            "text": counts.get("text", 0),
            "text": counts.get("text", 0),
            "success rate(%)": counts.get("text", 0) / total * 100,
            "collisiontext(%)": counts.get("collision", 0) / total * 100,
            "text(%)": counts.get("text", 0) / total * 100,
            "text(%)": counts.get("text", 0) / total * 100,
        }
        # commentepisodecomment
        stag = exp_df[exp_df["category"] == "text"]
        if len(stag) > 0:
            row["textavg_dist"] = stag["final_dist"].mean()
            row["textavg_speed"] = stag["avg_speed"].mean()
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    csv_path = OUTPUT_DIR / "failure_mode_analysis.csv"
    summary_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\ntextSaved: {csv_path}")
    print(summary_df.to_string(index=False))

    # ── comment ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6.5))

    categories = ["text", "collision", "text", "text"]
    colors = {"text": "#4CAF50", "collision": "#F44336", "comment": "#FF9800", "comment": "#42A5F5"}
    display_names = [r["Experiment"] for r in summary_rows]

    # Add n= labels to experiment names
    x_labels = []
    for r in summary_rows:
        total = r["textepisodetext"]
        x_labels.append(f"{r['Experiment']}\n(N={total})")

    x = np.arange(len(display_names))

    bar_width = 0.18
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * bar_width

    for i, cat in enumerate(categories):
        values = [r.get(f"{cat}text(%)", 0) for r in summary_rows]
        bars = ax.bar(x + offsets[i], values, bar_width, label=cat,
                      color=colors[cat], edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, values):
            if v >= 1.5:  # only label visible bars
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                        f"{v:.1f}", ha="center", va="bottom", fontsize=9,
                        fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10.5)
    ax.set_ylabel("text (%)", fontsize=13)
    ax.set_title("text4.10 textExperimenttext", fontsize=15, fontweight="bold", pad=20)
    # Legend well above bars with enough clearance
    ax.legend(bbox_to_anchor=(0.5, 1.12), loc="lower center",
              ncol=4, fontsize=11, frameon=True, edgecolor="#DDDDDD",
              fancybox=True)
    ax.set_ylim(0, 95)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig_path = OUTPUT_DIR / "fig4_10_failure_modes.png"
    fig.tight_layout(pad=3.0)
    fig.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\ntextSaved: {fig_path}")

    # ── commentanalysis: comment episode comment ──────────────────────
    print("\n" + "=" * 60)
    print("  text episode textanalysis")
    print("=" * 60)
    for exp_name, display_name in EXPERIMENTS.items():
        stag = all_df[(all_df["experiment"] == exp_name) & (all_df["category"] == "text")]
        if stag.empty:
            print(f"\n{display_name}: text episode")
            continue
        print(f"\n{display_name}: {len(stag)} text episode")
        print(f"  textdistance: {stag['final_dist'].mean():.2f} m "
              f"(std={stag['final_dist'].std():.2f})")
        print(f"  textvelocity: {stag['avg_speed'].mean():.3f} m/s "
              f"(std={stag['avg_speed'].std():.3f})")
        print(f"  textobstacledistance: {stag['min_obs_dist'].mean():.3f} m")
        print(f"  text: {stag['best_progress'].mean():.1f}%")


if __name__ == "__main__":
    main()
