# Fed-VLM: Federated Vision-Language Models for Privacy-Preserving 3D Brain Tumor Subregion Segmentation Across Heterogeneous Clinical Institutions

Official PyTorch and MONAI implementation of **Fed-VLM**, a communication-efficient, privacy-preserving 3D multimodal Federated Learning (FL) framework for diffuse glioma subregion segmentation (**Whole Tumor [WT]**, **Tumor Core [TC]**, and **Enhancing Tumor [ET]**) across the 23-institution **MICCAI FeTS 2022** network ($N = 1,251$ multi-parametric MRI volumes).

Fed-VLM aligns 3D volumetric bottleneck features with frozen 512-D CLIP embeddings synthesized automatically from training-time 3D tumor morphology, applies **branch-selective Differential Privacy (`DP-FedAvg`)** or **6.50 KB Spectral Adapter PEFT** strictly to the semantic projection head, and executes **100% report-free at test time** with zero adapter inference overhead.

---

## Key Highlights

- **100% Report-Free 3D Volumetric Inference**: Synthesizes standardized 29-word clinical descriptions ($\le 49$ CLIP BPE tokens) from training mask volumes ($V_{\mathrm{WT}}, V_{\mathrm{TC}}, V_{\mathrm{ET}}, V_{\mathrm{ED}}$) and 3D Right-Anterior-Superior (RAS) centroids during training, while detaching both CLIP and the adapter at test time (`68.4 GFLOPs`, `~28 ms/volume`, zero clinical circularity or test-time PHI exposure).
- **Prevents Adapter Spectral Rank Collapse**: Singular Value Decomposition (SVD) and 100-seed Marchenko-Pastur analyses show that naive non-IID adapter training collapses onto mega-client directions ($\mathrm{sr} = 2.83 / 128$), whereas **Frozen Adapters (`A3`/`A13`, `0.0 MB` payload, exact $\varepsilon = 0$)**, **Frozen Semi-Orthogonal Projections (`A7`, $\kappa = 1.00$)**, **Branch-Selective `DP-FedAvg` (`A5`/`A8`)**, and **Trainable Spectral PEFT (`A10`, `6.50 KB` payload, $\kappa = 1.52, \mathrm{sr} = 81.66$)** preserve conditioning and encoder semantic gradient flow.
- **Branch-Selective Differential Privacy vs. Whole-Model DP Collapse**: Applying $L_2$ clipping ($C = 1.0$) and Gaussian noise ($\sigma_{\mathrm{dp}} = 0.05$) strictly to the 328,704-parameter adapter (`DP-Fed-VLM`) eliminates white-box bias-gradient report re-identification (`100.0% -> 0.0%`, raising inferred tumor-volume error from `0.00 mL` to `62.37 mL` MAE) without corrupting 3D convolutional skip connections (unlike whole-model DP `A12`, which collapses segmentation to `0.2149` Mean Dice).
- **14 Systematic Ablations / 17 Federated 50-Round Benchmarks (`A1`–`A14`)**: Verified across $N_{\mathrm{val}} = 246$ held-out cases with 5,000-resample 95% bootstrap confidence intervals, Active-Surface and Penalized HD95, 21-hospital fairness breakdowns, and simultaneous 32-comparison Holm-Bonferroni and Global Benjamini-Hochberg FDR controls.

---

## Dataset Access (MICCAI FeTS 2022 / BraTS)

All experiments use the publicly available, de-identified **RSNA-ASNR-MICCAI Brain Tumor Segmentation (BraTS) / Federated Tumor Segmentation (FeTS 2022)** multi-institutional dataset ($K = 23$ hospitals, $N = 1,251$ 4-channel mpMRI volumes: `T1`, `T1ce`, `T2`, `FLAIR`):

- **Official Data Portal (Synapse ID `syn27046444`)**: https://www.synapse.org/Synapse:syn27046444/wiki/616571
- **Client Partitioning & Deterministic Split**:
  - Institutional mapping ($K = 23$ sites): `src/clients.csv`
  - Exact Seed=42 client-stratified 80/20 split ($N_{\mathrm{train}} = 1,005$; full held-out cohort $N_{\mathrm{val,full}} = 246$ across 21 active validation hospitals; site-balanced fast monitoring subset $N_{\mathrm{val,fast}} = 38$): `experiments/train_val_split.json`

*(Note: Raw `.nii.gz` and preprocessed `.npz` patient MRI scans are governed by the Synapse/FeTS data usage agreement and are not redistributed in this repository.)*

---

## Four-Stage Methodological Pipeline

```mermaid
flowchart LR
    S1["Stage 1: 3D MONAI Preprocessing<br/>& Morphology-to-CLIP Synthesis"] --> S2["Stage 2: Decoupled 3D SegResNet<br/>+ Bottleneck VLM / Spectral Adapter"]
    S2 --> S3["Stage 3: 50-Round Synchronous FedAvg<br/>& Branch-Selective DP-FedAvg"]
    S3 --> S4["Stage 4: Report-Free 3D Inference<br/>& 32-Test Non-Parametric Evaluation"]
```

1. **Stage 1 (`src/preprocess_monai.py`, `src/synth_captions.py`, `src/clip_text_embed.py`)**: Co-registered 4-channel mpMRI volumes and ground-truth masks are standardized to RAS orientation, resampled to $1.0\ \mathrm{mm}^3$ isotropic spacing, foreground-cropped, Z-score normalized over non-zero intracranial voxels per channel, and padded/cropped to $4 \times 128 \times 128 \times 128$. Training masks are converted into 29-word morphological descriptions and encoded into frozen 512-D `openai/clip-vit-base-patch32` vectors.
2. **Stage 2 (`src/vlm_adapter.py`, `src/train_ablation_A10_spectral_adapter.py`)**: A 4,705,748-parameter 3D SegResNet extracts $128 \times 16^3$ bottleneck features. A zero-BatchNorm/zero-LayerNorm `VLMAdapter` (328,704 params, `1.31 MB`) or `SpectralVLMAdapter` ($W_\ell = U_\ell \, \mathrm{diag}(s_\ell) \, V_\ell^\top$, 1,664 trainable params, `6.50 KB`) projects pooled features onto $\mathbb{S}^{511}$ under compound loss $L_{\mathrm{DiceCE}} + \lambda_{\mathrm{VLM}} L_{\mathrm{VLM}}$.
3. **Stage 3 (`src/train_fedavg2.py`, `src/train_ablation_A5.py`)**: Across $R = 50$ synchronous rounds ($m = 6/23$ hospitals uniformly sampled per round, $E = 2$ local epochs, batch size $B = 1$, FP16 AMP), global updates are aggregated via sample-proportional FedAvg, with branch-selective DP ($C = 1.0, \sigma_{\mathrm{dp}} = 0.05$) protecting adapter updates.
4. **Stage 4 (`src/visualize_inference.py`, `src/eval_metrics.py`, `src/update_manuscript_round2_after_gpu.py`)**: At inference, the text encoder and adapter are detached; unseen 4-channel MRI volumes pass solely through the trained 3D SegResNet backbone.

---

## Summary of Held-Out Benchmark Results (N = 246)

| Configuration / Ablation | Adapter Payload / Dir | 50-Rd Traffic ($m=6$) | WT Dice | TC Dice | ET Dice | Global Mean Dice | Long-Tail 19-Site ET |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Whole-Model DP-SimAgg / ADP-FL (`A12`)** | `1.31 MB` (All DP) | `11.56 GB` | `0.2198` | `0.2302` | `0.1946` | `0.2149` | `0.2213` |
| **Stateful `FedPID` Vision Aggregator (`A11`)** | `0.00 MB` ($\lambda=0$) | `10.77 GB` | `0.7107` | `0.8227` | `0.8060` | `0.7798` | `0.6972` |
| **Numeric-Only 7-D Control, No CLIP (`A9`)** | `67.1 KB` (7-D Head) | `10.82 GB` | `0.7282` | `0.8160` | `0.7997` | `0.7813` | `0.7005` |
| **Shuffled-Caption Sanity Control (`A6`, 0% Match)** | `1.31 MB` | `11.56 GB` | `0.7419` | `0.8276` | `0.8049` | `0.7915` | `0.6933` |
| **`FednnU-Net` 6-Level 3D `DynUNet` (`A14`, 16.67M)** | `0.00 MB` ($\lambda=0$) | `40.00 GB` | `0.7353` | `0.8263` | `0.8098` | `0.7904` | `0.6985` |
| **Vision-Only 3D SegResNet FL Baseline ($\lambda=0$)** | `0.00 MB` ($\lambda=0$) | `10.77 GB` | `0.7489` | `0.8213` | `0.8091` | `0.7931` | `0.7083` |
| **Fed-VLM Standard Trainable MLP (`A2`)** | `1.31 MB` | `11.56 GB` | `0.7344` | `0.8255` | `0.8071` | `0.7890` | `0.6953` |
| **Fed-VLM Multi-Style `k mod 3` (`A4`)** | `1.31 MB` | `11.56 GB` | `0.7282` | `0.8258` | `0.8105` | `0.7882` | `0.7077` |
| **Fed-VLM Frozen Random (`A3` S=42 / `A13` S=123)** | **`0.00 MB`** ($\varepsilon=0$) | **`10.77 GB`** | `0.7106 / 0.7203` | `0.8250 / 0.8296` | `0.8209 / 0.8090` | `0.7855 / 0.7863` | `0.7224 / 0.7030` |
| **Fed-VLM Frozen Semi-Orthogonal (`A7`, $\kappa=1.00$)** | **`0.00 MB`** ($\varepsilon=0$) | **`10.77 GB`** | `0.7211` | `0.8311` | `0.8134` | `0.7885` | `0.7137` |
| **Fed-VLM Spectral Adapter PEFT (`A10`, Ours)** | **`6.50 KB`** | **`10.774 GB`** | **`0.7582`** | `0.8250` | `0.8200` | **`0.8011`** | `0.7331` |
| **DP-Fed-VLM Flagship (`A5` S=42 / `A8` S=123, Ours)** | `1.31 MB` (DP, 0% Re-ID) | `11.56 GB` | `0.7378 / 0.7429` | `0.8256` / **`0.8346`** | **`0.8226`** / `0.8202` | `0.7953 / 0.7992` | **`0.7334`** / `0.7201` |

---

## Repository Structure

```text
fets_project/
├── README.md
├── src/
│   ├── clients.csv                                  # 23-institution FeTS 2022 Subject_ID -> Partition_ID table
│   ├── preprocess_monai.py                          # Stage 1: Deterministic 5-step 3D MONAI preprocessing (.nii.gz -> .npz)
│   ├── synth_captions.py                            # Stage 1: 3D tumor morphology-to-text 29-word caption synthesis
│   ├── captions.json                                # Synthesized 29-word captions for all N = 1,251 subjects
│   ├── clip_text_embed.py                           # Stage 1: Frozen 512-D openai/clip-vit-base-patch32 extractor
│   ├── generate_styled_embeddings_A4.py             # Stage 1: 3-style heterogeneous institutional captions & embeddings (A4)
│   ├── dataset.py                                   # Stage 2: BraTSPreprocDataset loader (4x128^3 mpMRI + mask + 512-D CLIP)
│   ├── vlm_adapter.py                               # Stage 2: Zero-BatchNorm 328,704-param bottleneck VLMAdapter
│   ├── eval_metrics.py                              # Stage 4: Subregion Dice & 95th-percentile Hausdorff Distance (HD95)
│   ├── train_fedavg2.py                             # Stage 3: Core 50-round FedAvg engine (Vision Baseline & Ablations A1-A2)
│   ├── train_ablation_A3.py                         # Ablation A3: Frozen Kaiming-Random VLMAdapter (0.0 MB payload)
│   ├── train_ablation_A4.py                         # Ablation A4: Cross-institutional reporting-style heterogeneity (k mod 3)
│   ├── train_ablation_A5.py                         # Ablation A5: Flagship branch-selective DP-Fed-VLM (C=1.0, sigma_dp=0.05)
│   ├── train_ablation_A6_shuffled_captions.py       # Ablation A6: Deranged shuffled-caption sanity control (0% match)
│   ├── train_ablation_A7_orthogonal_adapter.py      # Ablation A7: Frozen QR semi-orthogonal projection (W^T W = I, kappa=1.00)
│   ├── train_ablation_A8_seed_stability.py          # Ablation A8: Independent Seed=123 replication of flagship DP-Fed-VLM
│   ├── round2_fl_common.py                          # Shared federated AMP & paired Wilcoxon N=246 harness for A9-A14
│   ├── train_ablation_A9_numeric_only_control.py    # Ablation A9: 7-D physical morphology Smooth-L1 regression without CLIP
│   ├── train_ablation_A10_spectral_adapter.py       # Ablation A10: Trainable 6.50 KB SpectralVLMAdapter PEFT
│   ├── train_ablation_A11_fedpid_baseline.py        # Ablation A11: Stateful FeTS 2024 FedPID vision aggregator
│   ├── train_ablation_A12_dpsimagg_adpfl_baseline.py# Ablation A12: Whole-model adaptive DP-FL (DP-SimAgg / ADP-FL)
│   ├── train_ablation_A13_frozen_multiseed.py       # Ablation A13: Independent Seed=123 replication of Frozen VLMAdapter
│   ├── train_ablation_A14_fednnunet_baseline.py     # Ablation A14: Federated 16.67M-param 6-level 3D DynUNet (FednnU-Net)
│   ├── visualize_inference.py                       # Stage 4: Report-free 3D test inference & qualitative slice overlays
│   ├── stats_plot.py                                # 23-site volumetric cohort statistics & 3x3 client slice matrices
│   ├── run_revision_cpu_analyses.py                 # CLIP BPE/PCA checks, style Kruskal-Wallis, & checkpoint SVD diagnostics
│   ├── run_round2_cpu_analyses.py                   # Exact binomial RDP, white-box PHI re-ID audit, 100-seed MP SVD, & RSA
│   └── update_manuscript_round2_after_gpu.py        # Unified 17-run master tables, 32-test Holm/Global BH-FDR, & 300-DPI plots
└── experiments/
    ├── train_val_split.json                         # Exact Seed=42 80/20 client-stratified split (1,005 train / 246 val / 38 fast)
    └── revision_round2/                             # Verified held-out master summary CSVs (N = 246)
```

---

## Installation & Environment Setup

Tested on Python 3.10+ with PyTorch (CUDA-enabled GPU with $\ge 8\ \mathrm{GB}$ VRAM recommended for 3D SegResNet runs; $\ge 10\ \mathrm{GB}$ VRAM for 16.67M 3D `DynUNet` `A14`):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install "monai[nibabel]>=1.3.0" transformers numpy pandas scipy matplotlib seaborn tqdm
```

---

## Step-by-Step Usage & Reproduction

### 1. Stage 1: 3D MONAI Preprocessing & Frozen CLIP Embedding Extraction

Place the downloaded FeTS 2022 training cases (`FeTS2022_XXXXX/{t1,t1ce,t2,flair,seg}.nii.gz`) under `data_raw/training/MICCAI_FeTS2022_TrainingData/`, then run:

```bash
# 1) Run deterministic 5-step 3D MONAI preprocessing -> saves 4x128x128x128 .npz files to data_preproc/
python src/preprocess_monai.py

# 2) Synthesize 29-word clinical captions from 3D training mask morphology -> src/captions.json
python src/synth_captions.py

# 3) Extract frozen 512-D CLIP embeddings (openai/clip-vit-base-patch32) -> src/text_embeddings.json
python src/clip_text_embed.py

# 4) Generate 3-style heterogeneous client embeddings (k mod 3) for Ablation A4
python src/generate_styled_embeddings_A4.py
```

### 2. Stage 3: Federated Training & Systematic Ablations (`A1`–`A14`)

All training scripts use `experiments/train_val_split.json` ($R = 50$ communication rounds, $m = 6/23$ clients/round, $E = 2$ local epochs, batch size $B = 1$, AdamW $\eta = 10^{-4}, \omega = 10^{-5}$, FP16 AMP) and support checkpoint resumption (`--resume` on `A9`–`A14`):

```bash
# Vision-Only 3D SegResNet FL Baseline & Multimodal Sweeps (A1-A2: adjust VLM_LAMBDA / LOCAL_EPOCHS in train_fedavg2.py)
python src/train_fedavg2.py

# Core Fed-VLM Ablations (A3-A8)
python src/train_ablation_A3.py                          # A3: Frozen Random VLMAdapter (0.0 MB payload)
python src/train_ablation_A4.py                          # A4: Multi-style k mod 3 dictation heterogeneity
python src/train_ablation_A5.py                          # A5: Flagship Branch-Selective DP-Fed-VLM (Seed=42)
python src/train_ablation_A6_shuffled_captions.py        # A6: Shuffled-caption derangement control (0% match)
python src/train_ablation_A7_orthogonal_adapter.py       # A7: Frozen QR semi-orthogonal projection (kappa=1.00)
python src/train_ablation_A8_seed_stability.py           # A8: Flagship DP-Fed-VLM multi-seed replication (Seed=123)

# Extended PEFT, Non-Linguistic & External Federated Baselines (A9-A14)
python src/train_ablation_A9_numeric_only_control.py     # A9: 7-D physical morphology regression without CLIP
python src/train_ablation_A10_spectral_adapter.py        # A10: Trainable 6.50 KB SpectralVLMAdapter PEFT
python src/train_ablation_A11_fedpid_baseline.py         # A11: Like-for-like stateful FedPID vision aggregator
python src/train_ablation_A12_dpsimagg_adpfl_baseline.py # A12: Whole-model adaptive DP-FL (DP-SimAgg / ADP-FL)
python src/train_ablation_A13_frozen_multiseed.py        # A13: Frozen VLMAdapter replication at Seed=123
python src/train_ablation_A14_fednnunet_baseline.py      # A14: Federated 16.67M 6-level 3D DynUNet (FednnU-Net)
```

*(Note: Scripts `A9`–`A14` also support `python src/train_ablation_A10_spectral_adapter.py --self-check` for fast CPU dry-run verification prior to 50-round GPU execution.)*

### 3. Stage 4: Report-Free Inference, Privacy/SVD/RSA Audits & Statistical Verification

```bash
# Report-free 3D volumetric inference & 1x3 axial prediction overlays
python src/visualize_inference.py

# Cohort volumetric statistics & 3x3 top-client verification slices
python src/stats_plot.py

# CLIP BPE/PCA stability, style non-confounding, & SVD rank-collapse diagnostics
python src/run_revision_cpu_analyses.py

# Exact integer-order binomial RDP, (sigma_dp, C) sweep, white-box PHI re-ID audit, 100-seed MP SVD, & cross-modal RSA
python src/run_round2_cpu_analyses.py

# Unified 17-run (A1-A14) 95% Bootstrap CIs, Clean/Penalized HD95, 21-site fairness, & 32-test Holm / Global BH-FDR
python src/update_manuscript_round2_after_gpu.py
```

---

## Ethics & Data Governance

This work analyzes exclusively retrospective, fully anonymized, skull-stripped multi-parametric neuroimaging volumes from the public RSNA-ASNR-MICCAI BraTS and FeTS 2022 challenge repositories, where original IRB approvals, informed consent (or IRB-approved waiver), and HIPAA/GDPR de-identification were completed by the contributing institutions in accordance with the Declaration of Helsinki.

---

## License & Acknowledgements

We thank the organizers and 23 contributing clinical institutions of the **MICCAI Federated Tumor Segmentation (FeTS)** and **BraTS** challenges for curating and providing open access to the multi-institutional neuro-oncology mpMRI benchmark.
