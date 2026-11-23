import os
import re
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. SETUP PATHS
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = PROJECT_ROOT / "experiments"
COMP_FIG_DIR = EXP_DIR / "comparison_figures"
COMP_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Standardize matplotlib styling for academic paper
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

def parse_run_name(folder_name):
    """Extract lambda and epoch values from folder names (e.g., run_lambda_0.1_ep2)"""
    lam_match = re.search(r"lambda_([0-9.]+)", folder_name)
    ep_match = re.search(r"ep_?(\d+)", folder_name)
    
    lam = float(lam_match.group(1)) if lam_match else 0.0
    ep = int(ep_match.group(1)) if ep_match else 1
    
    if lam == 0.0:
        label = f"Baseline (λ={lam}, E={ep})"
    else:
        label = f"Fed-VLM (λ={lam}, E={ep})"
    
    # Create a sort key to logically order the runs: Baseline first, then by lambda, then epochs
    sort_key = (lam, ep)
    return lam, ep, label, sort_key

# ==========================================
# 2. DISCOVER & LOAD RUN DATA
# ==========================================
runs = []
print(f"Scanning {EXP_DIR} for run folders...")

for d in EXP_DIR.iterdir():
    if d.is_dir() and d.name.startswith("run_lambda_"):
        per_case_path = d / "final_per_case_metrics.csv"
        logs_path = d / "train_logs.json"
        
        if per_case_path.exists() and logs_path.exists():
            lam, ep, label, sort_key = parse_run_name(d.name)
            
            # Load Data
            df_cases = pd.read_csv(per_case_path)
            with open(logs_path, "r") as f:
                logs = json.load(f)
                
            runs.append({
                "folder": d.name,
                "label": label,
                "lambda": lam,
                "epoch": ep,
                "sort_key": sort_key,
                "df_cases": df_cases,
                "logs": logs
            })

# Sort runs logically (Baseline -> 0.1 -> 0.2)
runs = sorted(runs, key=lambda x: x["sort_key"])
palette = sns.color_palette("tab10", len(runs))

if not runs:
    print("No valid run folders found. Please check your experiments directory.")
    exit()

print(f"Found {len(runs)} complete runs. Generating outputs...\n")

# ==========================================
# 3. GENERATE TABLE 2: MASTER ABLATION TABLE
# ==========================================
table_rows = []
all_cases_list = []

for r in runs:
    df = r["df_cases"]
    df["Run_Label"] = r["label"]
    all_cases_list.append(df)
    
    # Calculate means and stds safely
    metrics = {}
    for col in ["Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean"]:
        metrics[col] = f"{df[col].mean():.4f} ± {df[col].std():.4f}"
        
    for col in ["HD95_Whole", "HD95_Core", "HD95_Enh"]:
        if col in df.columns:
            clean_hd = df[col].replace([np.inf, -np.inf, 373.13], np.nan).dropna()
            metrics[col] = f"{clean_hd.mean():.2f} ± {clean_hd.std():.2f}"
        else:
            metrics[col] = "N/A"
            
    # Calculate overall Mean HD95
    if "HD95_Whole" in df.columns:
        mean_hd95 = df[["HD95_Whole", "HD95_Core", "HD95_Enh"]].replace([np.inf, -np.inf, 373.13], np.nan).mean(axis=1)
        metrics["Mean_HD95"] = f"{mean_hd95.mean():.2f} ± {mean_hd95.std():.2f}"
    else:
        metrics["Mean_HD95"] = "N/A"

    table_rows.append({
        "Configuration": r["label"],
        "WT Dice": metrics["Dice_Whole"],
        "TC Dice": metrics["Dice_Core"],
        "ET Dice": metrics["Dice_Enh"],
        "Mean Dice": metrics["Dice_Mean"],
        "Mean HD95 (mm)": metrics["Mean_HD95"]
    })

master_table = pd.DataFrame(table_rows)
out_csv = EXP_DIR / "ablation_master_table.csv"
master_table.to_csv(out_csv, index=False)
print(f"[Placeholder Table 2] Saved to: {out_csv}")

# ==========================================
# 4. GENERATE FIGURE 5: FEDERATED CONVERGENCE
# ==========================================
plt.figure(figsize=(9, 5))
for idx, r in enumerate(runs):
    logs = r["logs"]
    rounds_x = [e["round"] + 1 for e in logs]
    mean_dices = [e.get("mean_dice", np.mean([e["val"]["whole"][0], e["val"]["core"][0], e["val"]["enh"][0]])) for e in logs]
    
    linestyle = "--" if r["lambda"] == 0.0 else "-"
    plt.plot(rounds_x, mean_dices, label=r["label"], color=palette[idx], linestyle=linestyle, linewidth=2.2)

plt.title("Ablation A1 & A2: Federated Training Convergence", fontweight="bold")
plt.xlabel("Communication Round", fontweight="bold")
plt.ylabel("Validation Mean Dice Score", fontweight="bold")
plt.grid(True, linestyle=":", alpha=0.6)
plt.legend(loc="lower right")
plt.tight_layout()
out_fig5 = EXP_DIR / "comparison_all_runs_convergence.png"
plt.savefig(out_fig5)
plt.close()
print(f"[Placeholder Figure 5] Saved to: {out_fig5}")

# ==========================================
# 5. GENERATE FIGURE 6: SUBREGION CONVERGENCE
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)
regions = [("whole", "Whole Tumor (WT)"), ("core", "Tumor Core (TC)"), ("enh", "Enhancing Tumor (ET)")]

for reg_idx, (reg_key, reg_title) in enumerate(regions):
    ax = axes[reg_idx]
    for idx, r in enumerate(runs):
        logs = r["logs"]
        rounds_x = [e["round"] + 1 for e in logs]
        reg_dices = [e["val"][reg_key][0] for e in logs]
        linestyle = "--" if r["lambda"] == 0.0 else "-"
        ax.plot(rounds_x, reg_dices, label=r["label"], color=palette[idx], linestyle=linestyle, linewidth=2)
    
    ax.set_title(reg_title)
    ax.set_xlabel("Communication Round")
    if reg_idx == 0:
        ax.set_ylabel("Validation Dice Score")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")

plt.suptitle("Subregion Validation Convergence Across Configurations", fontsize=14, fontweight="bold", y=1.03)
out_fig6 = COMP_FIG_DIR / "2_convergence_subregions.png"
plt.savefig(out_fig6)
plt.close()
print(f"[Placeholder Figure 6] Saved to: {out_fig6}")

# ==========================================
# 6. GENERATE FIGURE 7: GROUPED BAR PLOT
# ==========================================
combined_df = pd.concat(all_cases_list, ignore_index=True)

bar_melt = combined_df.melt(
    id_vars=["Run_Label"],
    value_vars=["Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean"],
    var_name="Metric",
    value_name="Dice_Score"
)
bar_melt["Metric"] = bar_melt["Metric"].replace({
    "Dice_Whole": "Whole Tumor",
    "Dice_Core": "Tumor Core",
    "Dice_Enh": "Enhancing Tumor",
    "Dice_Mean": "Mean Dice"
})

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(
    data=bar_melt, x="Metric", y="Dice_Score", hue="Run_Label",
    ax=ax, palette=palette, edgecolor="black", errorbar=None
)

# Add value annotations on bars
for container in ax.containers:
    ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8, fontweight="bold")

ax.set_title("Ablation Study: Held-Out Test Performance Across Configurations", fontweight="bold")
ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Dice Similarity Coefficient")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(title="Configuration", loc="lower right")
plt.tight_layout()
out_fig7 = COMP_FIG_DIR / "3_ablation_bar_comparison.png"
plt.savefig(out_fig7)
plt.close()
print(f"[Placeholder Figure 7] Saved to: {out_fig7}")

# ==========================================
# 7. GENERATE FIGURE 8: PER-CASE BOXPLOTS
# ==========================================
fig, ax = plt.subplots(figsize=(12, 5.5))
sns.boxplot(
    data=bar_melt, x="Metric", y="Dice_Score", hue="Run_Label",
    ax=ax, palette=palette, showfliers=False
)

ax.set_title(f"Per-Patient Dice Distribution Across Unseen Test Cases (N = {len(runs[0]['df_cases'])})", fontweight="bold")
ax.set_xlabel("Tumor Subregion")
ax.set_ylabel("Dice Similarity Coefficient")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend(title="Configuration", loc="lower left")
plt.tight_layout()
out_fig8 = COMP_FIG_DIR / "4_ablation_per_case_boxplots.png"
plt.savefig(out_fig8)
plt.close()
print(f"[Placeholder Figure 8] Saved to: {out_fig8}")

print("\nAll files successfully generated and saved!")