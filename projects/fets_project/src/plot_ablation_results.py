import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for faster figure rendering without GUI overhead

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from scipy.stats import wilcoxon
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ==========================================
# 1. PATHS & PUBLICATION STYLING
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_ROOT = PROJECT_ROOT / "experiments"
OUT_FIG_DIR = EXP_ROOT / "comparison_figures"

LAMBDA_PATTERN = re.compile(r"lambda_([0-9.]+)")
REGIONS = (
    ("whole", "Whole Tumor (WT)"),
    ("core", "Tumor Core (TC)"),
    ("enh", "Enhancing Tumor (ET)"),
)
BAR_METRIC_MAP = {
    "WT_Dice_Numeric": "Whole Tumor",
    "TC_Dice_Numeric": "Tumor Core",
    "ET_Dice_Numeric": "Enhancing Tumor",
    "Mean_Dice_Numeric": "Average Dice",
}
BOX_REGION_MAP = {
    "Dice_Whole": "Whole Tumor (WT)",
    "Dice_Core": "Tumor Core (TC)",
    "Dice_Enh": "Enhancing Tumor (ET)",
    "Dice_Mean": "Patient Mean Dice",
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def parse_lambda_from_name(folder_name: str) -> float | None:
    """Extracts float lambda value from 'run_lambda_0.1' or returns None."""
    match = LAMBDA_PATTERN.search(folder_name)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None


def load_run_logs(logs_file: Path) -> dict[str, np.ndarray] | None:
    """Loads train_logs.json once and extracts all series as compact arrays."""
    with logs_file.open("r", encoding="utf-8") as f:
        logs = json.load(f)
    if not logs:
        return None

    rounds = np.fromiter((e["round"] + 1 for e in logs), dtype=np.int32, count=len(logs))
    whole = np.fromiter((e["val"]["whole"][0] for e in logs), dtype=np.float64, count=len(logs))
    core = np.fromiter((e["val"]["core"][0] for e in logs), dtype=np.float64, count=len(logs))
    enh = np.fromiter((e["val"]["enh"][0] for e in logs), dtype=np.float64, count=len(logs))
    mean_dice = np.fromiter(
        (
            e["mean_dice"] if "mean_dice" in e else (w + c + en) / 3.0
            for e, w, c, en in zip(logs, whole, core, enh)
        ),
        dtype=np.float64,
        count=len(logs),
    )
    return {"rounds": rounds, "whole": whole, "core": core, "enh": enh, "mean": mean_dice}


def compute_paired_pvalue(current: pd.Series, baseline: pd.Series) -> str:
    """Computes paired test against baseline aligned strictly on Subject_ID."""
    cur_aligned, base_aligned = current.align(baseline, join="inner")
    if cur_aligned.empty or len(cur_aligned) != len(current):
        return "N/A"

    diff = cur_aligned.to_numpy() - base_aligned.to_numpy()
    if np.all(diff == 0):
        return "1.0000e+00" if HAS_SCIPY else "t=0.00"

    if HAS_SCIPY:
        _, p_val = wilcoxon(diff)
        return f"{p_val:.4e}" + (" *" if p_val < 0.05 else "")

    t_stat = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12)
    return f"t={t_stat:.2f}"


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Discover runs and parse JSON logs once
    runs = []
    for d in EXP_ROOT.iterdir():
        logs_file = d / "train_logs.json"
        if d.is_dir() and logs_file.exists():
            lam_val = parse_lambda_from_name(d.name)
            if lam_val == 0.0:
                label = f"λ = {lam_val} (Baseline)"
            elif lam_val is not None:
                label = f"λ = {lam_val}"
            else:
                label = d.name

            runs.append({
                "dir": d,
                "name": d.name,
                "lambda": lam_val,
                "label": label,
                "sort_key": lam_val if lam_val is not None else float("inf"),
                "logs": load_run_logs(logs_file),
                "per_case_file": d / "final_per_case_metrics.csv",
            })

    runs.sort(key=lambda x: x["sort_key"])
    if not runs:
        raise RuntimeError(f"No experiment folders containing 'train_logs.json' found in {EXP_ROOT}")

    print(f"Found {len(runs)} experiment run(s): {[r['label'] for r in runs]}")
    palette = sns.color_palette("tab10", max(len(runs), 3))
    color_map = {r["label"]: palette[idx] for idx, r in enumerate(runs)}

    # ==========================================
    # 3. PLOT 1: MEAN DICE CONVERGENCE CURVE
    # ==========================================
    print("1. Generating Mean Dice Training Convergence Curve...")
    fig, ax = plt.subplots(figsize=(9, 5))

    for r in runs:
        logs = r["logs"]
        if logs is None:
            continue

        rounds = logs["rounds"]
        mean_dices = logs["mean"]
        color = color_map[r["label"]]
        linestyle = "--" if r["lambda"] == 0.0 else "-"

        ax.plot(rounds, mean_dices, label=r["label"], color=color, linestyle=linestyle, linewidth=2.2, alpha=0.9)
        best_idx = int(np.argmax(mean_dices))
        ax.scatter(
            rounds[best_idx],
            mean_dices[best_idx],
            color=color,
            s=70,
            zorder=5,
            edgecolor="black",
            label=f"{r['label']} Best ({mean_dices[best_idx]:.4f} @ R{rounds[best_idx]})",
        )

    ax.set_title("Federated Training Convergence: Validation Mean Dice vs. Communication Round")
    ax.set_xlabel("Federated Communication Round")
    ax.set_ylabel("Validation Mean Dice Score")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(OUT_FIG_DIR / "1_convergence_mean_dice.png")
    plt.close(fig)

    # ==========================================
    # 4. PLOT 2: SUBREGION CONVERGENCE (1x3 GRID)
    # ==========================================
    print("2. Generating Subregion Convergence Curves (Whole, Core, Enhancing)...")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)

    for reg_idx, (reg_key, reg_title) in enumerate(REGIONS):
        ax = axes[reg_idx]
        for r in runs:
            logs = r["logs"]
            if logs is None:
                continue

            linestyle = "--" if r["lambda"] == 0.0 else "-"
            ax.plot(
                logs["rounds"],
                logs[reg_key],
                label=r["label"],
                color=color_map[r["label"]],
                linestyle=linestyle,
                linewidth=2,
            )

        ax.set_title(reg_title)
        ax.set_xlabel("Communication Round")
        if reg_idx == 0:
            ax.set_ylabel("Validation Dice Score")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right")

    fig.suptitle("Subregion Validation Convergence Across VLM Loss Weights (λ)", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUT_FIG_DIR / "2_convergence_subregions.png")
    plt.close(fig)

    # ==========================================
    # 5. PLOT 3 & 4 + MASTER CSV (FINAL UNSEEN TEST SET)
    # ==========================================
    completed_runs = [r for r in runs if r["per_case_file"].exists()]
    if not completed_runs:
        print("[Info] No completed runs with 'final_per_case_metrics.csv' yet. Generated convergence curves from 'train_logs.json'.")
        print(f"\nAll comparison plots saved to: {OUT_FIG_DIR}")
        return

    print(f"3. Generating Final Held-Out Test Comparisons for {len(completed_runs)} completed run(s)...")

    # Read each per-case CSV exactly once
    loaded_cases: list[tuple[dict, pd.DataFrame]] = []
    baseline_dice: pd.Series | None = None
    for r in completed_runs:
        df_cases = pd.read_csv(r["per_case_file"]).sort_values("Subject_ID")
        df_cases["Run_Label"] = r["label"]
        df_cases["Lambda"] = r["lambda"]
        loaded_cases.append((r, df_cases))
        if baseline_dice is None and r["lambda"] == 0.0:
            baseline_dice = df_cases.set_index("Subject_ID")["Dice_Mean"]

    master_rows = []
    dice_cols = ["Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean"]
    hd95_cols = ["HD95_Whole", "HD95_Core", "HD95_Enh"]

    for r, df_cases in loaded_cases:
        stat_cols = dice_cols + (hd95_cols if "HD95_Whole" in df_cases.columns else [])
        stats = df_cases[stat_cols].agg(["mean", "std"])

        if r["lambda"] == 0.0:
            p_val_str = "Ref (Baseline)"
        elif baseline_dice is not None:
            p_val_str = compute_paired_pvalue(df_cases.set_index("Subject_ID")["Dice_Mean"], baseline_dice)
        else:
            p_val_str = "N/A"

        row_dict = {
            "Experiment": r["label"],
            "VLM_Lambda": r["lambda"],
            "WT_Dice": f"{stats.loc['mean', 'Dice_Whole']:.4f} ± {stats.loc['std', 'Dice_Whole']:.4f}",
            "TC_Dice": f"{stats.loc['mean', 'Dice_Core']:.4f} ± {stats.loc['std', 'Dice_Core']:.4f}",
            "ET_Dice": f"{stats.loc['mean', 'Dice_Enh']:.4f} ± {stats.loc['std', 'Dice_Enh']:.4f}",
            "Mean_Dice": f"{stats.loc['mean', 'Dice_Mean']:.4f} ± {stats.loc['std', 'Dice_Mean']:.4f}",
            "Mean_Dice_Numeric": stats.loc["mean", "Dice_Mean"],
            "WT_Dice_Numeric": stats.loc["mean", "Dice_Whole"],
            "TC_Dice_Numeric": stats.loc["mean", "Dice_Core"],
            "ET_Dice_Numeric": stats.loc["mean", "Dice_Enh"],
            "p_value_vs_Baseline": p_val_str,
        }
        if "HD95_Whole" in df_cases.columns:
            row_dict["WT_HD95"] = f"{stats.loc['mean', 'HD95_Whole']:.2f} ± {stats.loc['std', 'HD95_Whole']:.2f}"
            row_dict["TC_HD95"] = f"{stats.loc['mean', 'HD95_Core']:.2f} ± {stats.loc['std', 'HD95_Core']:.2f}"
            row_dict["ET_HD95"] = f"{stats.loc['mean', 'HD95_Enh']:.2f} ± {stats.loc['std', 'HD95_Enh']:.2f}"

        master_rows.append(row_dict)

    master_df = pd.DataFrame(master_rows)
    display_cols = [c for c in master_df.columns if not c.endswith("_Numeric")]
    master_df[display_cols].to_csv(EXP_ROOT / "ablation_master_table.csv", index=False)

    # --- PLOT 3: Grouped Bar Chart Across Runs ---
    bar_melt = master_df.melt(
        id_vars=["Experiment"],
        value_vars=list(BAR_METRIC_MAP.keys()),
        var_name="Metric",
        value_name="Dice_Score",
    )
    bar_melt["Metric"] = bar_melt["Metric"].map(BAR_METRIC_MAP)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=bar_melt,
        x="Metric",
        y="Dice_Score",
        hue="Experiment",
        ax=ax,
        palette=color_map,
        edgecolor="black",
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8, fontweight="bold")

    ax.set_title("Ablation Study: Held-Out Test Performance Across VLM Loss Weights (λ)")
    ax.set_xlabel("Evaluation Metric (Unseen 20% Test Split)")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.set_ylim(0, min(1.05, bar_melt["Dice_Score"].max() * 1.18))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower right")
    fig.savefig(OUT_FIG_DIR / "3_ablation_bar_comparison.png")
    plt.close(fig)

    # --- PLOT 4: Per-Case Boxplot Distribution on Unseen Cases ---
    combined_cases_df = pd.concat((df for _, df in loaded_cases), ignore_index=True)
    melted_cases = combined_cases_df.melt(
        id_vars=["Subject_ID", "Run_Label"],
        value_vars=dice_cols,
        var_name="Region",
        value_name="Dice",
    )
    melted_cases["Region"] = melted_cases["Region"].map(BOX_REGION_MAP)

    n_cases = combined_cases_df["Subject_ID"].nunique()
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=melted_cases,
        x="Region",
        y="Dice",
        hue="Run_Label",
        ax=ax,
        palette=color_map,
        showfliers=False,
    )
    ax.set_title(f"Per-Patient Dice Distribution Across Unseen Test Cases (N = {n_cases})")
    ax.set_xlabel("Tumor Subregion")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower left")
    fig.savefig(OUT_FIG_DIR / "4_ablation_per_case_boxplots.png")
    plt.close(fig)

    print("\n=== MASTER ABLATION TABLE (SAVED TO experiments/ablation_master_table.csv) ===")
    print(master_df[display_cols].to_string(index=False))
    print(f"\nAll comparison plots saved to: {OUT_FIG_DIR}")


if __name__ == "__main__":
    main()