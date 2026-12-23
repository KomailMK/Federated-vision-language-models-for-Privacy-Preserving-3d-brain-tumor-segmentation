# src/stats_plot.py
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURATION & PUBLICATION STYLING
# ==========================================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

CLIENTS_CSV = SRC_DIR / "clients.csv" if (SRC_DIR / "clients.csv").exists() else PROJECT_ROOT / "clients.csv"
PREPROC_DIR = PROJECT_ROOT / "data_preproc"
CAPTIONS_FILE = SRC_DIR / "captions.json" if (SRC_DIR / "captions.json").exists() else PROJECT_ROOT / "captions.json"

FIG_DIR = PROJECT_ROOT / "figures"
STATS_DIR = PROJECT_ROOT / "stats_csv"
FIG_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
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
sns.set_palette("deep")

# Load clients.csv
df = pd.read_csv(CLIENTS_CSV)
df["Partition_ID"] = df["Partition_ID"].astype(str)

# Load real captions from captions.json if available
real_captions = {}
if CAPTIONS_FILE.exists():
    with open(CAPTIONS_FILE, "r", encoding="utf-8") as f:
        real_captions = json.load(f)

# ==========================================
# 2. PLOT 1A & 1B: CASES PER CLIENT
# ==========================================
print("1. Generating Cases per Client stats and charts...", flush=True)

client_counts = (
    df.groupby("Partition_ID")["Subject_ID"]
    .count()
    .reset_index()
    .rename(columns={"Subject_ID": "Case_Count"})
)

if client_counts["Partition_ID"].str.isdigit().all():
    client_counts["sort_key"] = client_counts["Partition_ID"].astype(int)
    client_counts = client_counts.sort_values("sort_key").drop(columns="sort_key")
else:
    client_counts = client_counts.sort_values("Partition_ID")

client_counts["Percentage"] = (client_counts["Case_Count"] / len(df) * 100).round(2)
client_counts["Short_Label"] = client_counts["Partition_ID"].apply(lambda x: f"C{x}")
client_counts.to_csv(STATS_DIR / "cases_per_client.csv", index=False)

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

mean_cases = client_counts["Case_Count"].mean()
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
plt.savefig(FIG_DIR / "cases_per_client.png")
plt.close()

# --- 1B: Horizontal Bar Chart ---
fig, ax = plt.subplots(figsize=(10, 8))
sorted_clients = client_counts.sort_values("Case_Count", ascending=True)
hbars = ax.barh(
    sorted_clients["Partition_ID"].apply(lambda x: f"Client {x}"),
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
plt.savefig(FIG_DIR / "cases_per_client_horizontal.png")
plt.close()

# ==========================================
# 3. EXTRACT REAL TUMOR VOLUMES & CAPTIONS FROM .NPZ
# ==========================================
print("2. Computing Tumor Volumes and Caption Lengths from ../data_preproc...", flush=True)

def get_subject_metrics(df_clients, preproc_dir):
    records = []
    found_files = 0
    missing_files = 0

    for _, row in df_clients.iterrows():
        subj = str(row["Subject_ID"])
        client = str(row["Partition_ID"])
        npz_path = preproc_dir / f"{subj}.npz"

        if npz_path.exists():
            found_files += 1
            data = np.load(npz_path)
            seg_data = data["seg"]
            # In 1x1x1 mm preprocessed space, 1000 voxels = 1.0 mL
            wt_vol = float(np.sum(seg_data > 0)) / 1000.0
            et_vol = float(np.sum(np.isin(seg_data, [3, 4]))) / 1000.0
        else:
            missing_files += 1
            continue

        if subj in real_captions:
            caption = real_captions[subj]
        else:
            size_desc = "large" if wt_vol >= 75 else ("moderate" if wt_vol >= 35 else "small")
            et_ratio = (et_vol / wt_vol * 100) if wt_vol > 0 else 0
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

    print(f"   [Success] Computed exact .npz volumes for {found_files} subjects (Skipped {missing_files} missing).", flush=True)
    return pd.DataFrame(records)

metrics_df = get_subject_metrics(df, PREPROC_DIR)
metrics_df.to_csv(STATS_DIR / "subject_tumor_and_caption_metrics.csv", index=False)

# ==========================================
# 4. PLOT 2 & 3: TUMOR VOLUME DISTRIBUTIONS
# ==========================================
print("3. Generating Tumor Volume Histograms and 23-Client Boxplots...", flush=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

sns.histplot(metrics_df["WT_Volume_mL"], kde=True, ax=axes[0], color="#1b9e77", bins=25, edgecolor="black")
axes[0].axvline(metrics_df["WT_Volume_mL"].median(), color="red", linestyle="--",
                label=f"Median: {metrics_df['WT_Volume_mL'].median():.1f} mL")
axes[0].set_title("Whole Tumor (WT) Volume Distribution")
axes[0].set_xlabel("Volume (mL / cm³)")
axes[0].set_ylabel("Number of Subjects")
axes[0].legend()
axes[0].grid(axis="y", linestyle=":", alpha=0.6)

sns.histplot(metrics_df["ET_Volume_mL"], kde=True, ax=axes[1], color="#d95f02", bins=25, edgecolor="black")
axes[1].axvline(metrics_df["ET_Volume_mL"].median(), color="blue", linestyle="--",
                label=f"Median: {metrics_df['ET_Volume_mL'].median():.1f} mL")
axes[1].set_title("Enhancing Tumor (ET) Volume Distribution")
axes[1].set_xlabel("Volume (mL / cm³)")
axes[1].set_ylabel("Number of Subjects")
axes[1].legend()
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

plt.suptitle("Global Tumor Volume Distributions Across Dataset", fontsize=14, fontweight="bold", y=1.03)
plt.savefig(FIG_DIR / "tumor_volume_distribution.png")
plt.close()

fig, ax = plt.subplots(figsize=(15, 5.5))
melted_vol = metrics_df.melt(
    id_vars=["Subject_ID", "Short_Client"],
    value_vars=["WT_Volume_mL", "ET_Volume_mL"],
    var_name="Subregion",
    value_name="Volume_mL",
)
melted_vol["Subregion"] = melted_vol["Subregion"].replace({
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
plt.savefig(FIG_DIR / "tumor_volume_by_client_boxplot.png")
plt.close()

# ==========================================
# 5. PLOT 4: CAPTION LENGTH DISTRIBUTION
# ==========================================
print("4. Generating Caption Length Distribution...", flush=True)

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

plt.suptitle("Clinical Caption Length Distribution", fontsize=14, fontweight="bold", y=1.03)
plt.savefig(FIG_DIR / "caption_length_distribution.png")
plt.close()

# ==========================================
# 6. PLOT 5: 3 CLIENTS x 3 CASES OVERLAYS (PNG)
# ==========================================
print("5. Generating 3 Clients x 3 Cases MRI + Mask Overlay Grid...", flush=True)

def get_2d_slice_and_mask(subj_id, preproc_dir):
    npz_path = preproc_dir / f"{subj_id}.npz"
    data = np.load(npz_path)
    # Channel 3 is FLAIR: shape (4, 128, 128, 128)
    img_3d = data["image"][3]
    seg_3d = data["seg"]

    tumor_slices = np.sum(seg_3d > 0, axis=(0, 1))
    best_slice = int(np.argmax(tumor_slices)) if np.max(tumor_slices) > 0 else img_3d.shape[2] // 2

    img_2d = np.rot90(img_3d[:, :, best_slice])
    seg_2d = np.rot90(seg_3d[:, :, best_slice])

    img_2d = (img_2d - np.min(img_2d)) / (np.max(img_2d) - np.min(img_2d) + 1e-8)
    return img_2d, seg_2d

top_3_clients = client_counts.sort_values("Case_Count", ascending=False)["Partition_ID"].tolist()[:3]

fig, axes = plt.subplots(3, 3, figsize=(9, 9.5))
for row_idx, client_id in enumerate(top_3_clients):
    # Filter to subjects that exist in metrics_df / data_preproc
    client_subjs = metrics_df[metrics_df["Partition_ID"] == client_id]["Subject_ID"].tolist()[:3]

    for col_idx in range(3):
        ax = axes[row_idx, col_idx]
        if col_idx < len(client_subjs):
            subj_id = client_subjs[col_idx]
            img_2d, seg_2d = get_2d_slice_and_mask(subj_id, PREPROC_DIR)

            ax.imshow(img_2d, cmap="gray")

            wt_mask = np.ma.masked_where(seg_2d == 0, seg_2d)
            et_mask = np.ma.masked_where(~np.isin(seg_2d, [3, 4]), seg_2d)

            ax.imshow(wt_mask, cmap="summer", alpha=0.45, vmin=0, vmax=4)
            ax.imshow(et_mask, cmap="autumn", alpha=0.75, vmin=0, vmax=4)

            ax.set_title(f"Client {client_id} | {subj_id}", fontsize=10, fontweight="bold")
        else:
            ax.axis("off")

        ax.set_xticks([])
        ax.set_yticks([])

plt.suptitle(
    "Representative MRI Scans with Tumor Overlays (Top 3 Clients × 3 Cases)\n"
    "[Green: Whole Tumor (WT) | Red: Enhancing Tumor (ET)]",
    fontsize=13, fontweight="bold", y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(FIG_DIR / "example_overlays_3x3.png")
plt.close()

# ==========================================
# 7. EXPORT PAPER SUMMARY TABLE (CSV)
# ==========================================
print("6. Exporting Paper Dataset Summary Table...", flush=True)

summary_table = metrics_df.groupby("Partition_ID").agg(
    Cases=("Subject_ID", "count"),
    WT_Mean_SD=("WT_Volume_mL", lambda x: f"{x.mean():.1f} ± {x.std():.1f}"),
    WT_Median_IQR=("WT_Volume_mL", lambda x: f"{x.median():.1f} ({x.quantile(0.75)-x.quantile(0.25):.1f})"),
    ET_Mean_SD=("ET_Volume_mL", lambda x: f"{x.mean():.1f} ± {x.std():.1f}"),
    ET_Median_IQR=("ET_Volume_mL", lambda x: f"{x.median():.1f} ({x.quantile(0.75)-x.quantile(0.25):.1f})"),
    Caption_Words_Mean=("Caption_Words", lambda x: f"{x.mean():.1f} ± {x.std():.1f}"),
).reset_index()

if summary_table["Partition_ID"].str.isdigit().all():
    summary_table["sort_key"] = summary_table["Partition_ID"].astype(int)
    summary_table = summary_table.sort_values("sort_key").drop(columns="sort_key")

summary_table.to_csv(STATS_DIR / "paper_dataset_table_summary.csv", index=False, encoding="utf-8-sig")

print(f"\nDone! Updated high-res PNGs saved to '{FIG_DIR}' and CSVs saved to '{STATS_DIR}'.", flush=True)