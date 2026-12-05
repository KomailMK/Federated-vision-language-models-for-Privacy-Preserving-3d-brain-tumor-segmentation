import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==========================================
# 1. PATHS & CONSTANTS
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = PROJECT_ROOT / "experiments"

_LAMBDA_RE = re.compile(r"lambda_([0-9.]+)")
_EPOCH_RE = re.compile(r"ep_?(\d+)")

DICE_COLS = ("Dice_Whole", "Dice_Core", "Dice_Enh", "Dice_Mean")
HD95_COLS = ("HD95_Whole", "HD95_Core", "HD95_Enh")
METRIC_LABELS = {
    "Dice_Whole": "Whole Tumor",
    "Dice_Core": "Tumor Core",
    "Dice_Enh": "Enhancing Tumor",
    "Dice_Mean": "Mean Dice",
}
REGIONS = (
    ("whole", "Whole Tumor (WT)"),
    ("core", "Tumor Core (TC)"),
    ("enh", "Enhancing Tumor (ET)"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Ablation A1/A2 master table and figures.")
    parser.add_argument("--exp-dir", type=Path, default=EXP_DIR, help="Root experiments directory containing run_lambda_* folders.")
    parser.add_argument("--comp-fig-dir", type=Path, default=None, help="Output directory for comparison figures (default: <exp-dir>/comparison_figures).")
    parser.add_argument("--table-name", type=str, default="ablation_master_table.csv", help="Filename for the master ablation CSV inside exp-dir.")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI for generated figures.")
    return parser.parse_args()


def configure_plot_style(dpi: int = 300) -> None:
    """Apply standardized academic paper styling to Matplotlib."""
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def parse_run_name(folder_name: str) -> Tuple[float, int, str, Tuple[float, int]]:
    """Extract lambda and epoch values from folder names (e.g., run_lambda_0.1_ep2)."""
    lam_match = _LAMBDA_RE.search(folder_name)
    ep_match = _EPOCH_RE.search(folder_name)

    lam = float(lam_match.group(1)) if lam_match else 0.0
    ep = int(ep_match.group(1)) if ep_match else 1

    if lam == 0.0:
        label = f"Baseline (λ={lam}, E={ep})"
    else:
        label = f"Fed-VLM (λ={lam}, E={ep})"

    # Order logically: Baseline first, then by lambda, then epochs
    return lam, ep, label, (lam, ep)


def discover_runs(exp_dir: Path) -> List[Dict[str, Any]]:
    """Scan experiment directory for completed run_lambda_* runs and cache trajectories."""
    if not exp_dir.is_dir():
        raise FileNotFoundError(f"Experiments directory not found: {exp_dir}")

    runs: List[Dict[str, Any]] = []
    print(f"Scanning {exp_dir} for run folders...")

    for d in exp_dir.iterdir():
        if not (d.is_dir() and d.name.startswith("run_lambda_")):
            continue
        per_case_path = d / "final_per_case_metrics.csv"
        logs_path = d / "train_logs.json"

        if not (per_case_path.exists() and logs_path.exists()):
            continue

        lam, ep, label, sort_key = parse_run_name(d.name)
        df_cases = pd.read_csv(per_case_path)
        with open(logs_path, "r", encoding="utf-8") as f:
            logs = json.load(f)

        rounds_x = [e["round"] + 1 for e in logs]
        mean_dices = [
            float(
                e.get(
                    "mean_dice",
                    (e["val"]["whole"][0] + e["val"]["core"][0] + e["val"]["enh"][0]) / 3.0,
                )
            )
            for e in logs
        ]
        subregion_dices = {
            reg_key: [e["val"][reg_key][0] for e in logs]
            for reg_key, _ in REGIONS
        }

        runs.append({
            "folder": d.name,
            "label": label,
            "lambda": lam,
            "epoch": ep,
            "sort_key": sort_key,
            "df_cases": df_cases,
            "rounds": rounds_x,
            "mean_dices": mean_dices,
            "subregion_dices": subregion_dices,
        })

    runs.sort(key=lambda x: x["sort_key"])
    return runs


def save_master_table(runs: List[Dict[str, Any]], out_csv: Path) -> pd.DataFrame:
    """Compute and write the master A1/A2 ablation metrics table."""
    table_rows = []
    for r in runs:
        df = r["df_cases"]
        metrics = {
            col: f"{df[col].mean():.4f} ± {df[col].std():.4f}"
            for col in DICE_COLS
        }

        if all(col in df.columns for col in HD95_COLS):
            mean_hd95 = (
                df[list(HD95_COLS)]
                .replace([np.inf, -np.inf, 373.13], np.nan)
                .mean(axis=1)
                .dropna()
            )
            metrics["Mean_HD95"] = (
                f"{mean_hd95.mean():.2f} ± {mean_hd95.std():.2f}"
                if not mean_hd95.empty
                else "N/A"
            )
        else:
            metrics["Mean_HD95"] = "N/A"

        table_rows.append({
            "Configuration": r["label"],
            "WT Dice": metrics["Dice_Whole"],
            "TC Dice": metrics["Dice_Core"],
            "ET Dice": metrics["Dice_Enh"],
            "Mean Dice": metrics["Dice_Mean"],
            "Mean HD95 (mm)": metrics["Mean_HD95"],
        })

    master_table = pd.DataFrame(table_rows)
    master_table.to_csv(out_csv, index=False)
    print(f"[Placeholder Table 2] Saved to: {out_csv}")
    return master_table


def plot_mean_convergence(runs: List[Dict[str, Any]], palette: List[Any], out_path: Path) -> None:
    """Generate Figure 5: federated validation Mean Dice convergence."""
    fig, ax = plt.subplots(figsize=(9, 5))
    for idx, r in enumerate(runs):
        linestyle = "--" if r["lambda"] == 0.0 else "-"
        ax.plot(
            r["rounds"],
            r["mean_dices"],
            label=r["label"],
            color=palette[idx],
            linestyle=linestyle,
            linewidth=2.2,
        )

    ax.set_title("Ablation A1 & A2: Federated Training Convergence", fontweight="bold")
    ax.set_xlabel("Communication Round", fontweight="bold")
    ax.set_ylabel("Validation Mean Dice Score", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Placeholder Figure 5] Saved to: {out_path}")


def plot_subregion_convergence(runs: List[Dict[str, Any]], palette: List[Any], out_path: Path) -> None:
    """Generate Figure 6: 3-panel subregion validation convergence."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=False)

    for reg_idx, (reg_key, reg_title) in enumerate(REGIONS):
        ax = axes[reg_idx]
        for idx, r in enumerate(runs):
            linestyle = "--" if r["lambda"] == 0.0 else "-"
            ax.plot(
                r["rounds"],
                r["subregion_dices"][reg_key],
                label=r["label"],
                color=palette[idx],
                linestyle=linestyle,
                linewidth=2,
            )

        ax.set_title(reg_title)
        ax.set_xlabel("Communication Round")
        if reg_idx == 0:
            ax.set_ylabel("Validation Dice Score")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower right")

    fig.suptitle("Subregion Validation Convergence Across Configurations", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[Placeholder Figure 6] Saved to: {out_path}")


def plot_metric_comparisons(
    runs: List[Dict[str, Any]],
    palette: List[Any],
    bar_out_path: Path,
    box_out_path: Path,
) -> None:
    """Generate Figure 7 (grouped bar plot) and Figure 8 (per-case boxplots)."""
    combined_df = pd.concat(
        [r["df_cases"].assign(Run_Label=r["label"]) for r in runs],
        ignore_index=True,
    )
    bar_melt = combined_df.melt(
        id_vars=["Run_Label"],
        value_vars=list(DICE_COLS),
        var_name="Metric",
        value_name="Dice_Score",
    )
    bar_melt["Metric"] = bar_melt["Metric"].map(METRIC_LABELS)

    # Figure 7: Grouped bar plot
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=bar_melt, x="Metric", y="Dice_Score", hue="Run_Label",
        ax=ax, palette=palette, edgecolor="black", errorbar=None,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=8, fontweight="bold")

    ax.set_title("Ablation Study: Held-Out Test Performance Across Configurations", fontweight="bold")
    ax.set_xlabel("Evaluation Metric")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower right")
    fig.tight_layout()
    fig.savefig(bar_out_path)
    plt.close(fig)
    print(f"[Placeholder Figure 7] Saved to: {bar_out_path}")

    # Figure 8: Per-case boxplots
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.boxplot(
        data=bar_melt, x="Metric", y="Dice_Score", hue="Run_Label",
        ax=ax, palette=palette, showfliers=False,
    )
    ax.set_title(
        f"Per-Patient Dice Distribution Across Unseen Test Cases (N = {len(runs[0]['df_cases'])})",
        fontweight="bold",
    )
    ax.set_xlabel("Tumor Subregion")
    ax.set_ylabel("Dice Similarity Coefficient")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Configuration", loc="lower left")
    fig.tight_layout()
    fig.savefig(box_out_path)
    plt.close(fig)
    print(f"[Placeholder Figure 8] Saved to: {box_out_path}")


def main() -> None:
    args = parse_args()
    exp_dir = args.exp_dir
    comp_fig_dir = args.comp_fig_dir if args.comp_fig_dir is not None else exp_dir / "comparison_figures"

    configure_plot_style(dpi=args.dpi)
    runs = discover_runs(exp_dir)
    if not runs:
        print("No valid run folders found. Please check your experiments directory.")
        return

    comp_fig_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(runs)} complete runs. Generating outputs...\n")
    palette = sns.color_palette("tab10", len(runs))

    save_master_table(runs, exp_dir / args.table_name)
    plot_mean_convergence(runs, palette, exp_dir / "comparison_all_runs_convergence.png")
    plot_subregion_convergence(runs, palette, comp_fig_dir / "2_convergence_subregions.png")
    plot_metric_comparisons(
        runs,
        palette,
        comp_fig_dir / "3_ablation_bar_comparison.png",
        comp_fig_dir / "4_ablation_per_case_boxplots.png",
    )
    print("\nAll files successfully generated and saved!")


if __name__ == "__main__":
    main()