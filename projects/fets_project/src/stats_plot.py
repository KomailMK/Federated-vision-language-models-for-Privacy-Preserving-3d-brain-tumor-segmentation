# src/stats_plot.py
import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==========================================
# 1. DEFAULT PATHS & STYLING
# ==========================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

CLIENTS_CSV = SRC_DIR / "clients.csv" if (SRC_DIR / "clients.csv").exists() else PROJECT_ROOT / "clients.csv"
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CAPTIONS_FILE = SRC_DIR / "captions.json" if (SRC_DIR / "captions.json").exists() else PROJECT_ROOT / "captions.json"
FIG_DIR = PROJECT_ROOT / "figures"
STATS_DIR = PROJECT_ROOT / "stats_csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate FeTS/BraTS dataset statistics, volume distributions, and overlay plots."
    )
    parser.add_argument("--clients-csv", type=Path, default=CLIENTS_CSV, help="Path to clients.csv mapping file.")
    parser.add_argument("--preproc-dir", type=Path, default=PREPROC_DIR, help="Directory containing preprocessed .npz volumes.")
    parser.add_argument("--captions-file", type=Path, default=CAPTIONS_FILE, help="Optional captions.json file.")
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR, help="Output directory for PNG figures.")
    parser.add_argument("--stats-dir", type=Path, default=STATS_DIR, help="Output directory for summary CSVs.")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI for generated figures.")
    return parser.parse_args()


def configure_plot_style(dpi: int = 300) -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": dpi,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    sns.set_palette("deep")


def _sort_by_partition(df_part: pd.DataFrame) -> pd.DataFrame:
    if not df_part.empty and df_part["Partition_ID"].str.isdigit().all():
        return (
            df_part.assign(_sort_key=df_part["Partition_ID"].astype(int))
            .sort_values("_sort_key")
            .drop(columns="_sort_key")
            .reset_index(drop=True)
        )
    return df_part.sort_values("Partition_ID").reset_index(drop=True)


def load_clients(clients_csv: Path) -> pd.DataFrame:
    if not clients_csv.is_file():
        raise FileNotFoundError(f"Clients CSV not found: {clients_csv}")
    df = pd.read_csv(clients_csv, usecols=["Subject_ID", "Partition_ID"])
    df["Subject_ID"] = df["Subject_ID"].astype(str).str.strip()
    df["Partition_ID"] = df["Partition_ID"].astype(str).str.strip()
    return df


def load_captions(captions_file: Path) -> Dict[str, str]:
    if not captions_file.is_file():
        return {}
    with open(captions_file, "r", encoding="utf-8") as f:
        raw_captions = json.load(f)
    return {
        str(k).strip(): (v["caption"] if isinstance(v, dict) and "caption" in v else str(v))
        for k, v in raw_captions.items()
    }


# ==========================================
# 2. PLOT 1A & 1B: CASES PER CLIENT
# ==========================================
def build_client_counts(df: pd.DataFrame, stats_dir: Path) -> pd.DataFrame:
    client_counts = (
        df.groupby("Partition_ID")["Subject_ID"]
        .count()
        .reset_index()
        .rename(columns={"Subject_ID": "Case_Count"})
    )
    client_counts = _sort_by_partition(client_counts)
    client_counts["Percentage"] = (client_counts["Case_Count"] / len(df) * 100).round(2)
    client_counts["Short_Label"] = "C" + client_counts["Partition_ID"]
    client_counts.to_csv(stats_dir / "cases_per_client.csv", index=False)
    return client_counts


def plot_client_counts(client_counts: pd.DataFrame, fig_dir: Path) -> None:
    mean_cases = client_counts["Case_Count"].mean()

    # --- 1A: Wide Vertical Bar Chart ---
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(
        client_counts["Short_Label"],
        client_counts["Case_Count"],
        color="#2b5c8f",
        edgecolor="black",
        width=0.68,
        alpha=0.9,
        zorder=3,
    )
    ax.axhline(
        mean_cases, color="#d95f02", linestyle="--", linewidth=1.8,
        label=f"Mean ({mean_cases:.1f} cases)", zorder=2,
    )
    for bar, pct in zip(bars, client_counts["Percentage"]):
        height = bar.get_height()
        ax.annotate(
            f"{height} ({pct:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center", va="bottom",
            rotation=90,
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
            zorder=4,
        )
    ax.set_title("Dataset Distribution: Number of Cases per Federated Client", pad=15)
    ax.set_xlabel("Federated Partition (Client ID)", labelpad=10)
    ax.set_ylabel("Number of Cases (Subjects)")
    ax.set_ylim(0, client_counts["Case_Count"].max() * 1.25)
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(loc="upper right", framealpha=0.95)
    fig.savefig(fig_dir / "cases_per_client.png")
    plt.close(fig)

    # --- 1B: Horizontal Bar Chart ---
    fig, ax = plt.subplots(figsize=(10, 8))
    sorted_clients = client_counts.sort_values("Case_Count", ascending=True)
    hbars = ax.barh(
        "Client " + sorted_clients["Partition_ID"],
        sorted_clients["Case_Count"],
        color="#2b5c8f",
        edgecolor="black",
        height=0.7,
        alpha=0.9,
        zorder=3,
    )
    ax.axvline(
        mean_cases, color="#d95f02", linestyle="--", linewidth=1.8,
        label=f"Mean ({mean_cases:.1f} cases)", zorder=2,
    )
    for bar, pct in zip(hbars, sorted_clients["Percentage"]):
        width = bar.get_width()
        ax.annotate(
            f" {width} ({pct:.2f}%)",
            xy=(width, bar.get_y() + bar.get_height() / 2),
            xytext=(4, 0),
            textcoords="offset points",
            ha="left", va="center",
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.8),
            zorder=4,
        )
    ax.set_title("Federated Client Size Ranking (Sorted by Case Count)")
    ax.set_xlabel("Number of Cases (Subjects)")
    ax.set_ylabel("Federated Partition")
    ax.set_xlim(0, sorted_clients["Case_Count"].max() * 1.18)
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.legend(loc="lower right")
    fig.savefig(fig_dir / "cases_per_client_horizontal.png")
    plt.close(fig)


# ==========================================
# 3. EXTRACT REAL TUMOR VOLUMES & CAPTIONS FROM .NPZ
# ==========================================
def get_subject_metrics(
    df_clients: pd.DataFrame,
    preproc_dir: Path,
    real_captions: Dict[str, str],
) -> pd.DataFrame:
    if not preproc_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed data directory not found: {preproc_dir}")

    records = []
    found_files = 0
    missing_files = 0

    for subj, client in zip(df_clients["Subject_ID"], df_clients["Partition_ID"]):
        npz_path = preproc_dir / f"{subj}.npz"
        if not npz_path.is_file():
            missing_files += 1
            continue

        found_files += 1
        with np.load(npz_path) as data:
            seg_data = data["seg"]
        # In 1x1x1 mm preprocessed space, 1000 voxels = 1.0 mL
        wt_vol = int(np.count_nonzero(seg_data > 0)) / 1000.0
        et_vol = int(np.count_nonzero((seg_data == 3) | (seg_data == 4))) / 1000.0

        if subj in real_captions:
            caption = real_captions[subj]
        else:
            size_desc = "large" if wt_vol >= 75 else ("moderate" if wt_vol >= 35 else "small")
            et_ratio = (et_vol / wt_vol * 100) if wt_vol > 0 else 0.0
            enh_desc = "pronounced" if et_ratio > 35 else "mild to moderate"
            caption = (
                f"Brain MRI of subject {subj} from client {client} showing a {size_desc} whole tumor "
                f"measuring {wt_vol:.1f} mL, with {enh_desc} enhancing core volume of {et_vol:.1f} mL "
                f"({et_ratio:.1f}% enhancing fraction) and surrounding peritumoral edema."
            )

        records.append({
            "Subject_ID": subj,
            "Partition_ID": client,
            "Short_Client": f"C{client}",
            "WT_Volume_mL": round(wt_vol, 2),
            "ET_Volume_mL": round(et_vol, 2),
            "Caption": caption,
            "Caption_Words": len(caption.split()),
            "Caption_Chars": len(caption),
        })

    print(
        f"   [Success] Computed exact .npz volumes for {found_files} subjects (Skipped {missing_files} missing).",
        flush=True,
    )
    return pd.DataFrame(records)


# ==========================================
# 4. PLOT 2 & 3: TUMOR VOLUME DISTRIBUTIONS
# ==========================================
def plot_volume_distributions(
    metrics_df: pd.DataFrame,
    client_counts: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    wt_med = metrics_df["WT_Volume_mL"].median()
    sns.histplot(metrics_df["WT_Volume_mL"], kde=True, ax=axes[0], color="#1b9e77", bins=25, edgecolor="black")
    axes[0].axvline(wt_med, color="red", linestyle="--", label=f"Median: {wt_med:.1f} mL")
    axes[0].set_title("Whole Tumor (WT) Volume Distribution")
    axes[0].set_xlabel("Volume (mL / cm³)")
    axes[0].set_ylabel("Number of Subjects")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    et_med = metrics_df["ET_Volume_mL"].median()
    sns.histplot(metrics_df["ET_Volume_mL"], kde=True, ax=axes[1], color="#d95f02", bins=25, edgecolor="black")
    axes[1].axvline(et_med, color="blue", linestyle="--", label=f"Median: {et_med:.1f} mL")
    axes[1].set_title("Enhancing Tumor (ET) Volume Distribution")
    axes[1].set_xlabel("Volume (mL / cm³)")
    axes[1].set_ylabel("Number of Subjects")
    axes[1].legend()
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Global Tumor Volume Distributions Across Dataset", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "tumor_volume_distribution.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 5.5))
    melted_vol = metrics_df.melt(
        id_vars=["Subject_ID", "Short_Client"],
        value_vars=["WT_Volume_mL", "ET_Volume_mL"],
        var_name="Subregion",
        value_name="Volume_mL",
    )
    melted_vol["Subregion"] = melted_vol["Subregion"].map({
        "WT_Volume_mL": "Whole Tumor (WT)",
        "ET_Volume_mL": "Enhancing Tumor (ET)",
    })

    sns.boxplot(
        data=melted_vol,
        x="Short_Client",
        y="Volume_mL",
        hue="Subregion",
        order=client_counts["Short_Label"].tolist(),
        ax=ax,
        palette=["#1b9e77", "#d95f02"],
        showfliers=True,
        fliersize=3,
    )
    ax.set_title("Tumor Volume Heterogeneity Across All 23 Federated Clients")
    ax.set_xlabel("Federated Partition (Client ID)")
    ax.set_ylabel("Tumor Volume (mL / cm³)")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(title="Tumor Region", loc="upper right")
    fig.savefig(fig_dir / "tumor_volume_by_client_boxplot.png")
    plt.close(fig)


# ==========================================
# 5. PLOT 4: CAPTION LENGTH DISTRIBUTION
# ==========================================
def plot_caption_lengths(metrics_df: pd.DataFrame, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    sns.histplot(metrics_df["Caption_Words"], kde=False, ax=axes[0], color="#7570b3", bins=15, edgecolor="black")
    axes[0].axvline(77, color="red", linestyle="--", linewidth=1.5, label="CLIP Token Limit (77)")
    axes[0].set_title("Caption Length (Word Count)")
    axes[0].set_xlabel("Number of Words")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle=":", alpha=0.6)

    sns.histplot(metrics_df["Caption_Chars"], kde=True, ax=axes[1], color="#e7298a", bins=20, edgecolor="black")
    axes[1].set_title("Caption Length (Character Count)")
    axes[1].set_xlabel("Number of Characters")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    fig.suptitle("Clinical Caption Length Distribution", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(fig_dir / "caption_length_distribution.png")
    plt.close(fig)


# ==========================================
# 6. PLOT 5: 3 CLIENTS x 3 CASES OVERLAYS (PNG)
# ==========================================
def get_2d_slice_and_mask(subj_id: str, preproc_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    npz_path = preproc_dir / f"{subj_id}.npz"
    with np.load(npz_path) as data:
        # Channel 3 is FLAIR: shape (4, 128, 128, 128)
        img_3d = data["image"][3]
        seg_3d = data["seg"]

        tumor_slices = np.count_nonzero(seg_3d, axis=(0, 1))
        best_slice = int(np.argmax(tumor_slices)) if tumor_slices.any() else img_3d.shape[2] // 2

        img_2d = np.rot90(np.asarray(img_3d[:, :, best_slice], dtype=np.float32)).copy()
        seg_2d = np.rot90(np.asarray(seg_3d[:, :, best_slice], dtype=np.uint8)).copy()

    img_min = float(img_2d.min())
    img_max = float(img_2d.max())
    img_2d = (img_2d - img_min) / (img_max - img_min + 1e-8)
    return img_2d, seg_2d


def plot_example_overlays(
    metrics_df: pd.DataFrame,
    client_counts: pd.DataFrame,
    preproc_dir: Path,
    fig_dir: Path,
) -> None:
    top_3_clients = client_counts.sort_values("Case_Count", ascending=False)["Partition_ID"].tolist()[:3]

    fig, axes = plt.subplots(3, 3, figsize=(9, 9.5))
    for row_idx in range(3):
        client_id = top_3_clients[row_idx] if row_idx < len(top_3_clients) else None
        client_subjs = (
            metrics_df.loc[metrics_df["Partition_ID"] == client_id, "Subject_ID"].tolist()[:3]
            if client_id is not None
            else []
        )

        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            if col_idx < len(client_subjs):
                subj_id = client_subjs[col_idx]
                img_2d, seg_2d = get_2d_slice_and_mask(subj_id, preproc_dir)

                ax.imshow(img_2d, cmap="gray")

                wt_mask = np.ma.masked_where(seg_2d == 0, seg_2d)
                et_mask = np.ma.masked_where(~((seg_2d == 3) | (seg_2d == 4)), seg_2d)

                ax.imshow(wt_mask, cmap="summer", alpha=0.45, vmin=0, vmax=4)
                ax.imshow(et_mask, cmap="autumn", alpha=0.75, vmin=0, vmax=4)

                ax.set_title(f"Client {client_id} | {subj_id}", fontsize=10, fontweight="bold")
            else:
                ax.axis("off")

            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Representative MRI Scans with Tumor Overlays (Top 3 Clients × 3 Cases)\n"
        "[Green: Whole Tumor (WT) | Red: Enhancing Tumor (ET)]",
        fontsize=13, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(fig_dir / "example_overlays_3x3.png")
    plt.close(fig)


# ==========================================
# 7. EXPORT PAPER SUMMARY TABLE (CSV)
# ==========================================
def _fmt_mean_sd(series: pd.Series) -> str:
    sd = series.std()
    return f"{series.mean():.1f} ± {(0.0 if pd.isna(sd) else sd):.1f}"


def _fmt_median_iqr(series: pd.Series) -> str:
    return f"{series.median():.1f} ({series.quantile(0.75) - series.quantile(0.25):.1f})"


def export_summary_table(metrics_df: pd.DataFrame, stats_dir: Path) -> pd.DataFrame:
    summary_table = metrics_df.groupby("Partition_ID").agg(
        Cases=("Subject_ID", "count"),
        WT_Mean_SD=("WT_Volume_mL", _fmt_mean_sd),
        WT_Median_IQR=("WT_Volume_mL", _fmt_median_iqr),
        ET_Mean_SD=("ET_Volume_mL", _fmt_mean_sd),
        ET_Median_IQR=("ET_Volume_mL", _fmt_median_iqr),
        Caption_Words_Mean=("Caption_Words", _fmt_mean_sd),
    ).reset_index()

    summary_table = _sort_by_partition(summary_table)
    summary_table.to_csv(stats_dir / "paper_dataset_table_summary.csv", index=False, encoding="utf-8-sig")
    return summary_table


def main() -> None:
    args = parse_args()
    df = load_clients(args.clients_csv)
    if df.empty:
        print(f"No client rows found in {args.clients_csv}.")
        return
    if not args.preproc_dir.is_dir():
        raise FileNotFoundError(f"Preprocessed data directory not found: {args.preproc_dir}")

    configure_plot_style(dpi=args.dpi)
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    args.stats_dir.mkdir(parents=True, exist_ok=True)

    real_captions = load_captions(args.captions_file)

    print("1. Generating Cases per Client stats and charts...", flush=True)
    client_counts = build_client_counts(df, args.stats_dir)
    plot_client_counts(client_counts, args.fig_dir)

    print(f"2. Computing Tumor Volumes and Caption Lengths from {args.preproc_dir}...", flush=True)
    metrics_df = get_subject_metrics(df, args.preproc_dir, real_captions)
    metrics_df.to_csv(args.stats_dir / "subject_tumor_and_caption_metrics.csv", index=False)
    if metrics_df.empty:
        print(f"No preprocessed .npz files matched in {args.preproc_dir}; skipping volume and overlay plots.")
        return

    print("3. Generating Tumor Volume Histograms and 23-Client Boxplots...", flush=True)
    plot_volume_distributions(metrics_df, client_counts, args.fig_dir)

    print("4. Generating Caption Length Distribution...", flush=True)
    plot_caption_lengths(metrics_df, args.fig_dir)

    print("5. Generating 3 Clients x 3 Cases MRI + Mask Overlay Grid...", flush=True)
    plot_example_overlays(metrics_df, client_counts, args.preproc_dir, args.fig_dir)

    print("6. Exporting Paper Dataset Summary Table...", flush=True)
    export_summary_table(metrics_df, args.stats_dir)

    print(f"\nDone! Updated high-res PNGs saved to '{args.fig_dir}' and CSVs saved to '{args.stats_dir}'.", flush=True)


if __name__ == "__main__":
    main()