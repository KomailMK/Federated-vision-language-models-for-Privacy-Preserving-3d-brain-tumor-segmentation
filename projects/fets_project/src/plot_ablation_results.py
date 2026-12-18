import os
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from scipy.stats import wilcoxon, ttest_rel
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ==========================================
# 1. PATHS & PUBLICATION STYLING
# ==========================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
EXP_ROOT = PROJECT_ROOT / "experiments"
OUT_FIG_DIR = EXP_ROOT / "comparison_figures"
OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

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

# ==========================================
# 2. DYNAMICALLY DISCOVER ALL EXPERIMENT RUNS
# ==========================================
def parse_lambda_from_name(folder_name):
    """Extracts float lambda value from 'run_lambda_0.1' or returns None."""
    match = re.search(r"lambda_([0-9.]+)", folder_name)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None

runs = []
for d in EXP_ROOT.iterdir():
    if d.is_dir() and (d / "train_logs.json").exists():
        lam_val = parse_lambda_from_name(d.name)
        label = f"λ = {lam_val} (Baseline)" if lam_val == 0.0 else (f"λ = {lam_val}" if lam_val is not None else d.name)
        sort_key = lam_val if lam_val is not None else 999.0
        runs.append({
            "dir": d,
            "name": d.name,
            "lambda": lam_val,
            "label": label,
            "sort_key": sort_key,
            "logs_file": d / "train_logs.json",
            "per_case_file": d / "final_per_case_metrics.csv",
            "summary_file": d / "final_paper_summary.csv",
        })

# Sort runs numerically by lambda (0.0, 0.05, 0.1, 0.2, ...)
runs = sorted(runs, key=lambda x: x["sort_key"])

if not runs:
    raise RuntimeError(f"No experiment folders containing 'train_logs.json' found in {EXP_ROOT}")

print(f"Found {len(runs)} experiment run(s): {[r['label'] for r in runs]}")
palette = sns.color_palette("tab10", max(len(runs), 3))


# ==========================================
# 3. PLOT 1: MEAN DICE CONVERGENCE CURVE
# ==========================================
print("1. Generating Mean Dice Training Convergence Curve...")
fig, ax = plt.subplots(figsize=(9, 5))

for idx, r in enumerate(runs):
    with open(r["logs_file"], "r") as f:
        logs = json.load(f)
    if not logs:
        continue

    rounds = [entry["round"] + 1 for entry in logs]
    mean_dices = [
        entry.get("mean_dice", np.mean([
            entry["val"]["whole"][0],
            entry["val"]["core"][0],
            entry["val"]["enh"][0]
        ]))
        for entry in logs
    ]

    color = palette[idx]
    linestyle = "--" if r["lambda"] == 0.0 else "-"
    ax.plot(rounds, mean_dices, label=r["label"], color=color, linestyle=linestyle, linewidth=2.2, alpha=0.9)

    # Highlight peak round with a star marker
    best_idx = int(np.argmax(mean_dices))
    ax.scatter(
        rounds[best_idx], mean_dices[best_idx],
        color=color, s=70, zorder=5, edgecolor="black",
        label=f"{r['label']} Best ({mean_dices[best_idx]:.4f} @ R{rounds[best_idx]})"
    )

ax.set_title("Federated Training Convergence: Validation Mean Dice vs. Communication Round")
ax.set_xlabel("Federated Communication Round")
ax.set_ylabel("Validation Mean Dice Score")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower right", frameon=True)

plt.savefig(OUT_FIG_DIR / "1_convergence_mean_dice.png")
plt.close()


# ==========================================
# 4. PLOT 2: SUBREGION CONVERGENCE (1x3 GRID)
# ==========================================
print("2. Generating Subregion Convergence Curves (Whole, Core, Enhancing)...")
regions = [("whole", "Whole Tumor (WT)"), ("core", "Tumor Core (TC)"), ("enh", "Enhancing Tumor (ET)")]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)

for reg_idx, (reg_key, reg_title) in enumerate(regions):
    ax = axes[reg_idx]
    for idx, r in enumerate(runs):
        with open(r["logs_file"], "r") as f:
            logs = json.load(f)
        if not logs:
            continue

        rounds = [entry["round"] + 1 for entry in logs]
        reg_dices = [entry["val"][reg_key][0] for entry in logs]
        linestyle = "--" if r["lambda"] == 0.0 else "-"

        ax.plot(rounds, reg_dices, label=r["label"], color=palette[idx], linestyle=linestyle, linewidth=2)

    ax.set_title(reg_title)
    ax.set_xlabel("Communication Round")
    if reg_idx == 0:
        ax.set_ylabel("Validation Dice Score")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

plt.suptitle("Subregion Validation Convergence Across VLM Loss Weights (λ)", fontsize=14, fontweight="bold", y=1.03)
plt.savefig(OUT_FIG_DIR / "2_convergence_subregions.png")
plt.close()


# ==========================================
# 5. PLOT 3 & 4 + MASTER CSV (FINAL UNSEEN TEST SET)
# ==========================================
completed_runs = [r for r in runs if r["per_case_file"].exists()]

if completed_runs:
    print(f"3. Generating Final Held-Out Test Comparisons for {len(completed_runs)} completed run(s)...")
    all_cases_list = []
    master_rows = []

    # Check if baseline (lambda == 0.0) exists for paired statistical testing
    baseline_df = None
    for r in completed_runs:
        if r["lambda"] == 0.0:
            baseline_df = pd.read_csv(r["per_case_file"]).sort_values("Subject_ID")
            break

    for r in completed_runs:
        df_cases = pd.read_csv(r["per_case_file"]).sort_values("Subject_ID")
        df_cases["Run_Label"] = r["label"]
        df_cases["Lambda"] = r["lambda"]
        all_cases_list.append(df_cases)

        # Compute p-value against baseline if available
        p_val_str = "Ref (Baseline)" if r["lambda"] == 0.0 else "N/A"
        if baseline_df is not None and r["lambda"] != 0.0 and len(df_cases) == len(baseline_df):
            if HAS_SCIPY:
                _, p_val = wilcoxon(df_cases["Dice_Mean"], baseline_df["Dice_Mean"])
                p_val_str = f"{p_val:.4e}" + (" *" if p_val < 0.05 else "")
            else:
                diff = df_cases["Dice_Mean"].values - baseline_df["Dice_Mean"].values
                t_stat = np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff)) + 1e-12)
                p_val_str = f"t={t_stat:.2f}"

        row_dict = {
            "Experiment": r["label"],
            "VLM_Lambda": r["lambda"],
            "WT_Dice": f"{df_cases['Dice_Whole'].mean():.4f} ± {df_cases['Dice_Whole'].std():.4f}",
            "TC_Dice": f"{df_cases['Dice_Core'].mean():.4f} ± {df_cases['Dice_Core'].std():.4f}",
            "ET_Dice": f"{df_cases['Dice_Enh'].mean():.4f} ± {df_cases['Dice_Enh'].std():.4f}",
            "Mean_Dice": f"{df_cases['Dice_Mean'].mean():.4f} ± {df_cases['Dice_Mean'].std():.4f}",
            "Mean_Dice_Numeric": df_cases["Dice_Mean"].mean(),
            "WT_Dice_Numeric": df_cases["Dice_Whole"].mean(),
            "TC_Dice_Numeric": df_cases["Dice_Core"].mean(),
            "ET_Dice_Numeric": df_cases["Dice_Enh"].mean(),
            "p_value_vs_Baseline": p_val_str,
        }
        if "HD95_Whole" in df_cases.columns:
            row_dict["WT_HD95"] = f"{df_cases['HD95_Whole'].mean():.2f} ± {df_cases['HD95_Whole'].std():.2f}"
            row_dict["TC_HD95"] = f"{df_cases['HD95_Core'].mean():.2f} ± {df_cases['HD95_Core'].std():.2f}"
            row_dict["ET_HD95"] = f"{df_cases['HD95_Enh'].mean():.2f} ± {df_cases['HD95_Enh'].std():.2f}"

        master_rows.append(row_dict)

    master_df = pd.DataFrame(master_rows)
    # Save clean table for paper
    display_cols = [c for c in master_df.columns if not c.endswith("_Numeric")]
    master_df[display_cols].to_csv(EXP_ROOT / "ablation_master_table.csv", index=False)

    # --- PLOT 3: Grouped Bar Chart Across Runs ---
    bar_melt = master_df.melt(
        id_vars=["Experiment"],
        value_vars=["WT_Dice_Numeric", "TC_Dice_Numeric", "ET_Dice_Numeric", "Mean_Dice_Numeric"],
        var_name="Metric",
        value_name="Dice_Score"
    )
    bar_melt["Metric"] = bar_melt["Metric"].replace({
        "WT_Dice_Numeric": "Whole Tumor",
        "TC_Dice_Numeric": "Tumor Core",
        "ET_Dice_Numeric": "Enhancing Tumor",
        "Mean_Dice_Numeric": "Average Dice"
    })

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=bar_melt, x="Metric", y="Dice_Score", hue="Experiment",
        ax=ax, palette=palette[:len(completed_runs)], edgecolor="black"
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8, fontweight="bold")

    ax.set_title("Ablation Study: Held-Out Test Performance Across VLM Loss Weights (λ)")
    ax.set_xlabel("Evaluation Metric (Unseen 20% Test Split)")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.set_ylim(0, min(1.05, bar_melt["Dice_Score"].max() * 1.18))
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower right")

    plt.savefig(OUT_FIG_DIR / "3_ablation_bar_comparison.png")
    plt.close()

    # --- PLOT 4: Per-Case Boxplot Distribution on Unseen Cases ---
    combined_cases_df = pd.concat(all_cases_list, ignore_index=True)
    melted_cases = combined_cases_df.melt(
        id_vars=["Subject_ID", "Run_Label"],
        value_vars=["Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean"],
        var_name="Region",
        value_name="Dice"
    )
    melted_cases["Region"] = melted_cases["Region"].replace({
        "Dice_Whole": "Whole Tumor (WT)",
        "Dice_Core": "Tumor Core (TC)",
        "Dice_Enh": "Enhancing Tumor (ET)",
        "Dice_Mean": "Patient Mean Dice"
    })

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.boxplot(
        data=melted_cases, x="Region", y="Dice", hue="Run_Label",
        ax=ax, palette=palette[:len(completed_runs)], showfliers=False
    )
    ax.set_title(f"Per-Patient Dice Distribution Across Unseen Test Cases (N = {len(df_cases)})")
    ax.set_xlabel("Tumor Subregion")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower left")

    plt.savefig(OUT_FIG_DIR / "4_ablation_per_case_boxplots.png")
    plt.close()

    print("\n=== MASTER ABLATION TABLE (SAVED TO experiments/ablation_master_table.csv) ===")
    print(master_df[display_cols].to_string(index=False))
else:
    print("[Info] No completed runs with 'final_per_case_metrics.csv' yet. Generated convergence curves from 'train_logs.json'.")

print(f"\nAll comparison plots saved to: {OUT_FIG_DIR}")