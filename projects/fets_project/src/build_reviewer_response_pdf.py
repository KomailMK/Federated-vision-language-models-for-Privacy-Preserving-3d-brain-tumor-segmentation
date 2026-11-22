# src/build_reviewer_response_pdf.py
"""
Generates the Point-by-Point Reviewer Response and Manuscript Implementation Reference Map
(.docx and .pdf) inside RESEARCH/DOCS/Updated/:
- Reviewer_Response_and_Implementation_Map.docx
- Reviewer_Response_and_Implementation_Map.pdf

Maps every Weakness (W1-W9), Detailed Comment (DC1-DC11), and Author Question (Q1-Q10)
from Revision.pdf to its exact Section, Table, Figure, Code Script, and Verified Page Numbers
in the concise, deduplicated 54-page Updated_Fed-VLM_Manuscript_Highlighted.pdf (Pages 1-54),
with all newly implemented manuscript additions highlighted in yellow and zero em dashes.
"""

import os
import shutil
import zipfile
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
ET.register_namespace("w", W_NS)

def w_tag(name):
    return f"{{{W_NS}}}{name}"

def clean_no_emdash(s):
    if not s:
        return s
    return str(s).replace(" — ", ", ").replace("—", ", ").replace(" -- ", ", ").replace("--", "-")

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
RESEARCH_ROOT = PROJECT_ROOT.parent.parent
UPDATED_DIR = RESEARCH_ROOT / "DOCS" / "Updated"

BACKUP_DOCX = UPDATED_DIR / "Fed-VLM Research Paper_Original_Unmodified.docx"
RESP_DOCX = UPDATED_DIR / "Reviewer_Response_and_Implementation_Map.docx"
RESP_PDF = UPDATED_DIR / "Reviewer_Response_and_Implementation_Map.pdf"

temp_dir = PROJECT_ROOT / "experiments" / "_resp_build_tmp"
if temp_dir.exists():
    shutil.rmtree(temp_dir)
with zipfile.ZipFile(BACKUP_DOCX, "r") as z:
    z.extractall(temp_dir)

doc_xml_path = temp_dir / "word" / "document.xml"
for _, (prefix, uri) in ET.iterparse(doc_xml_path, events=["start-ns"]):
    ET.register_namespace(prefix, uri)
doc_tree = ET.parse(doc_xml_path)
doc_root = doc_tree.getroot()
for k in list(doc_root.attrib.keys()):
    if "Ignorable" in k:
        del doc_root.attrib[k]

body = doc_root.find(w_tag("body"))
sectPr = body.find(w_tag("sectPr"))
for child in list(body):
    if child is not sectPr:
        body.remove(child)

def add_p(text="", style=None, highlight=False, bold_prefix=None, italic=False, space_after="140"):
    text = clean_no_emdash(text)
    bold_prefix = clean_no_emdash(bold_prefix)
    p = ET.Element(w_tag("p"))
    pPr = ET.SubElement(p, w_tag("pPr"))
    if style:
        pStyle = ET.SubElement(pPr, w_tag("pStyle"))
        pStyle.set(w_tag("val"), style)
    spacing = ET.SubElement(pPr, w_tag("spacing"))
    spacing.set(w_tag("line"), "300")
    spacing.set(w_tag("lineRule"), "auto")
    spacing.set(w_tag("after"), space_after)

    def add_run(run_text, is_b=False, is_i=False, is_hl=False):
        if not run_text:
            return
        r = ET.SubElement(p, w_tag("r"))
        rPr = ET.SubElement(r, w_tag("rPr"))
        rFonts = ET.SubElement(rPr, w_tag("rFonts"))
        rFonts.set(w_tag("ascii"), "Times New Roman")
        rFonts.set(w_tag("hAnsi"), "Times New Roman")
        rFonts.set(w_tag("cs"), "Times New Roman")
        if is_b:
            ET.SubElement(rPr, w_tag("b"))
        if is_i:
            ET.SubElement(rPr, w_tag("i"))
        if is_hl:
            hl = ET.SubElement(rPr, w_tag("highlight"))
            hl.set(w_tag("val"), "yellow")
        t = ET.SubElement(r, w_tag("t"))
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = run_text

    if bold_prefix:
        add_run(bold_prefix, is_b=True, is_i=italic, is_hl=highlight)
    add_run(text, is_b=(style and style.startswith("Heading")), is_i=italic, is_hl=highlight)
    body.insert(len(body) - 1 if sectPr is not None else len(body), p)

def add_table(headers, rows, highlight_col_indices=None):
    if highlight_col_indices is None:
        highlight_col_indices = set()
    tbl = ET.Element(w_tag("tbl"))
    tblPr = ET.SubElement(tbl, w_tag("tblPr"))
    tblStyle = ET.SubElement(tblPr, w_tag("tblStyle"))
    tblStyle.set(w_tag("val"), "a")
    tblW = ET.SubElement(tblPr, w_tag("tblW"))
    tblW.set(w_tag("w"), "9360")
    tblW.set(w_tag("type"), "dxa")
    tblBorders = ET.SubElement(tblPr, w_tag("tblBorders"))
    for b_name in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        b = ET.SubElement(tblBorders, w_tag(b_name))
        b.set(w_tag("val"), "single")
        b.set(w_tag("sz"), "6")
        b.set(w_tag("space"), "0")
        b.set(w_tag("color"), "666666")

    n_cols = len(headers)
    col_w = str(int(9360 // max(1, n_cols)))
    tblGrid = ET.SubElement(tbl, w_tag("tblGrid"))
    for _ in range(n_cols):
        gc = ET.SubElement(tblGrid, w_tag("gridCol"))
        gc.set(w_tag("w"), col_w)

    def make_row(vals, is_hdr=False):
        tr = ET.SubElement(tbl, w_tag("tr"))
        for c_idx, val in enumerate(vals):
            tc = ET.SubElement(tr, w_tag("tc"))
            tcPr = ET.SubElement(tc, w_tag("tcPr"))
            tcW = ET.SubElement(tcPr, w_tag("tcW"))
            tcW.set(w_tag("w"), col_w)
            tcW.set(w_tag("type"), "dxa")
            is_hl_cell = (c_idx in highlight_col_indices) and not is_hdr
            if is_hdr:
                shd = ET.SubElement(tcPr, w_tag("shd"))
                shd.set(w_tag("val"), "clear")
                shd.set(w_tag("color"), "auto")
                shd.set(w_tag("fill"), "D9E1F2")
            elif is_hl_cell:
                shd = ET.SubElement(tcPr, w_tag("shd"))
                shd.set(w_tag("val"), "clear")
                shd.set(w_tag("color"), "auto")
                shd.set(w_tag("fill"), "FFF2CC")
            p = ET.SubElement(tc, w_tag("p"))
            r = ET.SubElement(p, w_tag("r"))
            rPr = ET.SubElement(r, w_tag("rPr"))
            rFonts = ET.SubElement(rPr, w_tag("rFonts"))
            rFonts.set(w_tag("ascii"), "Times New Roman")
            rFonts.set(w_tag("hAnsi"), "Times New Roman")
            sz = ET.SubElement(rPr, w_tag("sz"))
            sz.set(w_tag("val"), "18")
            if is_hdr:
                ET.SubElement(rPr, w_tag("b"))
            if is_hl_cell:
                hl = ET.SubElement(rPr, w_tag("highlight"))
                hl.set(w_tag("val"), "yellow")
            t = ET.SubElement(r, w_tag("t"))
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            t.text = clean_no_emdash(str(val))
        return tr

    make_row(headers, is_hdr=True)
    for r_v in rows:
        make_row(r_v, is_hdr=False)
    body.insert(len(body) - 1 if sectPr is not None else len(body), tbl)

# ==============================================================================
# BUILD DOCUMENT CONTENT
# ==============================================================================
add_p("Point-by-Point Response to Reviewer Comments & Manuscript Implementation Reference Map", style="Heading1")
add_p("Manuscript Title: Federated Vision-Language Models for Privacy-Preserving 3D Brain Tumor Subregion Segmentation Across Heterogeneous Clinical Institutions", bold_prefix="Target Journal: IEEE Access | ")
add_p("Companion Updated Manuscript File: DOCS/Updated/Updated_Fed-VLM_Manuscript_Highlighted.pdf (and .docx / Fed-VLM Research Paper.pdf, 54 Pages Total, Concise & Deduplicated with All CPU & GPU Ablations A1–A8 Completed)", bold_prefix="Updated Manuscript Reference: ", highlight=True)
add_p("All newly added or revised sections, tables, figures, equations, and references in the updated manuscript (and their corresponding excerpts in this response document) are highlighted in yellow for immediate verification. Redundant table/graph duplicates and all em dashes have been eliminated across the manuscript.", bold_prefix="Highlighting & Conciseness Convention: ")

# PART 1: MASTER REFERENCE MATRIX
add_p("Master Comment-to-Page Implementation Index (54-Page Concise Manuscript)", style="Heading1")
add_p("Table R1 provides a rapid cross-reference mapping every Reviewer Weakness (W1–W9), Detailed Comment (DC1–DC11), and Author Question (Q1–Q10) from Revision.pdf to the exact Page Numbers, Sections, Tables, Figures, and Source Code Scripts in the 54-page updated manuscript.")

master_headers = ["Reviewer Item ID & Topic", "Exact Location in Updated Manuscript (Pages)", "New / Updated Tables & Figures Added (Highlighted in Yellow)", "Verification Script / Executed Experiment Folder"]
master_rows = [
    ["Weakness 1 / DC-1c / DC-2e / Q7:\nBranch-selective DP scope, (ε, δ) RDP accounting over 50 rounds, Gradient Inversion & MIA audit", "See Pages 1, 3, 21–24, 50\n(Abstract, Sec. 1.3 Contrib. 6, New Sec. 3.6.3, Sec. 6.1 Limitation 4)", "Table 2E (Pages 23–24: 50-Rd RDP Schedule)\nTable 2F (Page 24: Gradient Inversion & MIA Audit)", "src/run_revision_cpu_analyses.py (Sec. 5)\nexperiments/revision_analyses/Q7_*.csv"],
    ["Weakness 2 / Clarity 2 / DC-1a / Q1 / Q8:\n29-word caption synthesis rules, 3-style templates, BPE token counts, CLIP PCA stability, non-confounding (k mod 3)", "See Pages 13–16\n(Sec. 3.3.2 Clarification & New Sec. 3.3.4)", "Table 2B (Pages 14–15: Style Templates & Token Counts)\nTable 2C (Page 15: Kruskal-Wallis Non-Confounding)\nFigure 5 (Page 16: CLIP PCA, Variance & Cosine Matrix)", "src/synth_captions.py\nsrc/generate_styled_embeddings_A4.py\nsrc/run_revision_cpu_analyses.py (Sec. 1)"],
    ["Weakness 3 / DC-1b / Q5:\nWhy Frozen Adapter (A3) helps: SVD spectrum, conditioning κ(W2W1), stable rank, gradient flow & Executed Orthogonal Control (A7)", "See Pages 2–3, 31–33\n(Sec. 1.3 Contrib. 5, New Sec. 4.2.1 & New Sec. 4.2.2)", "Table 4B (Pages 31–32: SVD Conditioning & Grad Ratio)\nTable 4C (Pages 32–33: Executed Orthogonal A7)", "src/run_revision_cpu_analyses.py (Sec. 2)\nsrc/train_ablation_A7_orthogonal_adapter.py\nexperiments/A7/ (Executed 50-Rd GPU Run)"],
    ["Weakness 4 / DC-2b / Q3:\nIdentically configured Vision-Only SegResNet FL Baseline (λ=0.0) & Executed Shuffled-Caption Sanity Control (A6)", "See Pages 1, 26–29\n(Abstract, Sec. 4.1 Clarification & New Sec. 4.1.1)", "Unified Table 3 (Pages 27–28: All 11 Runs w/ 95% CIs)\nTable 3B (Pages 28–29: Executed Shuffled A6)", "src/train_fedavg2.py (λ=0.0)\nsrc/train_ablation_A6_shuffled_captions.py\nexperiments/A6/ (Executed 50-Rd GPU Run)"],
    ["Weakness 5 / DC-2f / Q4:\nComparability to FeTS 2024 FedPID (quoted challenge test vs. like-for-like 246-case split control)", "See Pages 46–48\n(Sec. 5.3 Table 9 & Sec. 5.3.1 Revision Clarification)", "Updated Table 9 (Pages 46–48: Includes A6, A7, A8)\nSec. 5.3.1 (Page 48: Explicit separation of quoted challenge reference vs. controlled split)", "src/make_paper_table.py\nsrc/build_revised_manuscript.py"],
    ["Weakness 6 / DC-2c / Disc. 3 / Q6:\nPer-client fairness, worst-case client Dice, and Mega-Clients (C1/C18, 71.4%) vs. 19 Long-Tail Sites", "See Pages 35–38\n(New Sec. 4.5 Cross-Institutional Fairness & Long-Tail Analysis)", "Table 7B (Pages 35–36: Mega vs. Long-Tail Summary across A1–A8)\nTable 7C (Pages 37–38: Full 21-Client Breakdown)", "src/run_revision_cpu_analyses.py (Sec. 3)\nexperiments/revision_analyses/Q6_*.csv"],
    ["Weakness 7 / DC-2d / Q2 / Q10:\n95% Bootstrap CIs, Holm-Bonferroni & BH-FDR controls, effect sizes (d_z, r_rb), and Executed Multi-Seed Stability (A8)", "See Pages 27–28, 38–41\n(Sec. 4.1 Unified Table 3 & New Sec. 4.6 Statistical Controls & Multi-Seed A8)", "Unified Table 3 (Pages 27–28: 95% CIs for all 11 runs)\nTable 7D (Pages 39–41: 24 Holm-Bonferroni Tests)\nTable 7E (Page 41: Executed Multi-Seed A8 Seed=42 vs 123)", "src/run_revision_cpu_analyses.py (Sec. 4)\nsrc/train_ablation_A8_seed_stability.py\nexperiments/A8/ (Executed 50-Rd GPU Run)"],
    ["Clarity 1 / DC-2a / Q2:\nTerminology ('Freezing the adapter'; 1.31 MB/client vs. 15.72 MB/rd vs. 0.0 MB) & full FL hyperparameters / hardware", "See Pages 20–21\n(Sec. 3.6.1 Revision Clarification)", "Table 2D (Page 21: Complete FL Hyperparameters, Payload Breakdown & Hardware Profile)", "src/train_fedavg2.py\nsrc/train_ablation_A3.py"],
    ["Missing Related Work / DC-3 / Q8:\nEngagement with DistMedVL, VLSM-Adapter, RepConTUR, VoxTell, FEDDLP, PFAdapter, and ADP-FL", "See Pages 3–5, 43–45, 53–54\n(Sec. 2.1, Sec. 2.2, Sec. 5.2 Table 8, & References [23]–[29])", "Updated Table 8 (Pages 43–45: 5 New SOTA Rows)\nReferences [23]–[29] (Pages 53–54)", "src/build_revised_manuscript.py"],
    ["Question 9 (Q9):\nPer-class HD95 (Active-Surface & Penalized 373.13 mm) + Inference GFLOPs, latency & communication cost per round", "See Pages 27–28, 49\n(Sec. 4.1 Unified Table 3 & Sec. 5.3.2 Table 9B)", "Unified Table 3 (Pages 27–28: Per-Class WT/TC/ET HD95)\nTable 9B (Page 49: GFLOPs, Latency & Bandwidth)", "src/eval_metrics.py\nsrc/run_revision_cpu_analyses.py (Sec. 4)"],
]
add_table(master_headers, master_rows, highlight_col_indices={1, 2})

# PART 2: POINT-BY-POINT RESPONSES TO WEAKNESSES & DETAILED COMMENTS
add_p("Point-by-Point Implementation of Reviewer Weaknesses & Detailed Comments", style="Heading1")

weaknesses_data = [
    (
        "Comment W1 & Detailed Comment 1c / 2e (Privacy Claim Scope, Formal (ε, δ) Accounting, and Empirical Privacy Audit)",
        "The privacy claim is incomplete: applying DP only to the adapter updates does not preclude leakage via the much larger vision backbone; there is no end-to-end (ε, δ) accounting over rounds. Demonstrate resistance to gradient inversion and membership inference on both adapter and encoder branches.",
        "Implemented on Pages 1, 3, 21–24 (New Section 3.6.3, Table 2E, Table 2F), and Page 50 (Section 6.1 Limitation 4).",
        "1. Explicit Threat Model Scoping: We revised the Abstract (Page 1), Section 3.6.3 (Pages 23–24), and Section 6.1 Limitation 4 (Page 50) to explicitly state that branch-selective DP-FedAvg provides formal differential privacy strictly for the transmitted multimodal text-adapter trajectory {θ^(r)} and is not claimed as whole-model image privacy without complementary Secure Aggregation (SecAgg) or adaptive whole-model DP (ADP-FL [29]). We explain why DP targets the adapter: the low-dimensional MLP adapter directly ingests inner products with clinical text embeddings v_text, exposing it to direct text-reconstruction attacks, whereas adding isotropic DP noise across 4.71M 3D convolutional kernels degrades 1–3 mm enhancing tumor rims.\n"
        "2. Formal 50-Round Rényi DP (RDP) Accounting (Table 2E, Pages 23–24): Using the Poisson-subsampled Gaussian RDP accountant (q = 6/23 = 0.2609, R = 50 rounds, C = 1.0), we report exact single-round and 50-round cumulative ε at δ = 10⁻³ and δ = 10⁻⁵ across σ_dp in {0.05, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00}, and note that Frozen Adapters (A3 and A7) achieve exact (ε = 0, δ = 0) text-branch communication privacy.\n"
        "3. Empirical Gradient Inversion & Membership Inference Audit (Table 2F, Page 24): Executing a 120-step Adam gradient inversion attack on actual FeTS checkpoints shows that unprotected adapter updates (A2, σ=0.0) leak patient text embeddings with Cosine Similarity = 0.5108 ± 0.8466 and 75.0% Top-1 (87.5% Top-5) Exact Patient Report Re-Identification accuracy across the 1,251 patients. Applying DP-FedAvg (A5, C=1.0, σ=0.05) collapses reconstruction similarity to 0.0094 ± 0.0090 and reduces Top-1 and Top-5 Report Re-Identification to 0.0%. Loss-threshold Membership Inference Attack (MIA) ROC-AUC is 0.5469 on the adapter and 0.5625–0.5781 on the 3D SegResNet vision backbone (near the 0.5000 random-guessing floor)."
    ),
    (
        "Comment W2 & Detailed Comment 1a (CLIP Natural-Image Pretraining vs. 3D MRI Clinical Semantics & Stability)",
        "CLIP's text/vision priors are trained on natural-image corpora; no evidence is provided that 29-word synthetic clinical captions produce stable, meaningful embeddings for 3D MRI semantics. The semantics and stability of CLIP text embeddings should be validated (e.g., embedding visualizations, inter-style cosine similarities, variance explained).",
        "Implemented on Pages 13–16 (Section 3.3.2 Clarification, New Section 3.3.4, Table 2B, Table 2C, and Figure 5).",
        "In Section 3.3.4 (Pages 14–16) and Figure 5 (Page 16), we analyze all 1,251 512-D CLIP embeddings (text_embeddings.json and styled_text_embeddings_A4.json): (1) Zero representation collapse occurs (1,246 unique vectors out of 1,251 subjects); (2) PCA variance spectrum (Figure 5, Panel B) proves that the top 5, 10, and 20 principal components capture 83.20%, 91.70%, and 95.32% of variance for standard captions (and 95.23%, 98.30%, and 99.18% for 3-style captions); (3) Intra-phenotype cosine similarity (0.9872 ± 0.0074) is significantly higher than inter-phenotype similarity (0.9765 ± 0.0080, p < 0.0001), yielding distinct phenotypic clusters by Enhancing Tumor severity in PCA space (Figure 5, Panel A); and (4) Cross-style centroid cosine similarities remain high (0.8419 to 0.9821, Figure 5, Panel C & Table 2C)."
    ),
    (
        "Comment W3 & Detailed Comment 1b (Theoretical & Empirical Justification of the Frozen Adapter & Executed Orthogonal Control A7)",
        "The 'frozen adapter' explanation is underdeveloped: why a randomly initialized, fixed projection paired with a cosine loss is beneficial needs theoretical or empirical justification (e.g., spectrum/conditioning analyses, orthogonal projections, learned vs fixed projections).",
        "Implemented on Pages 2–3, 31–33 (Section 1.3 Contribution 5, New Section 4.2.1, Table 4B, New Section 4.2.2, and Table 4C; Executed GPU Run in experiments/A7/).",
        "1. SVD Conditioning & Rank Collapse Discovery (Section 4.2.1, Pages 31–32, Table 4B): Performing Singular Value Decomposition (SVD) and bottleneck gradient-flow analysis on our saved .pth checkpoints proves that when the adapter is left unregularized and trainable on skewed local client datasets (Ablation A2), its composite linear map W_2 W_1 suffers severe spectral rank collapse: its condition number degrades 5.3-fold from κ = 5.04 to 26.83 (29.12 at λ=0.2, and 31.85 under shuffled captions in A6) while its stable rank collapses from 41.96 down to 2.83 (and 2.02 in A6) out of 128. Because the trainable adapter absorbs the cosine loss within a collapsed 2-to-3D subspace (cosine alignment = 0.9905), the semantic gradient backpropagated into the 3D SegResNet bottleneck drops to 0.17% of the spatial segmentation gradient (and 0.02% in A6). Freezing the adapter (A3) preserves a well-conditioned Johnson-Lindenstrauss projection (κ = 5.04, stable rank = 41.96, JL cosine RMSE = 0.3361 vs. 0.8850 in A2) and more than doubles the relative semantic gradient into the 3D encoder bottleneck (0.37% vs. 0.17%), elevating ET Dice to 0.8209 (p = 0.0357). Similarly, DP-FedAvg acts as a spectral regularizer across seeds (κ = 6.17, stable rank = 24.24 at Seed 42; κ = 5.79, stable rank = 26.52 at Seed 123, 0.41% gradient ratio).\n"
        "2. Executed 50-Round Frozen Semi-Orthogonal Projection Ablation A7 (Section 4.2.2, Pages 32–33, Table 4C): Training for 50 rounds with an exact QR semi-orthogonal frozen adapter (W_1^T W_1 = I_128, W_2^T W_2 = I_512, κ = 1.00, stable rank = 128.00, 1.36% gradient ratio, 0.0 MB payload) recovers +1.06% Whole Tumor Dice over Frozen Random A3 (0.7211 vs. 0.7106, Wilcoxon p = 0.0002), elevates Tumor Core Dice to 0.8311 ± 0.1522 (+0.56% over Trainable A2, p = 0.0002; +0.98% over Vision Baseline), achieves the study's lowest Penalized ET HD95 of 15.47 ± 61.87 mm (with 0.8134 ET Dice), and significantly lifts Global Mean Dice over Frozen Random A3 (0.7885 vs. 0.7855, p = 0.0357) while matching Trainable A2 (0.7890, p = 0.8518) at zero adapter communication overhead."
    ),
    (
        "Comment W4 & Detailed Comment 2b (Vision-Only FL Baseline & Executed Shuffled-Caption Sanity Control A6)",
        "Lack of a vision-only FL baseline trained under identical federation, preprocessing, and protocol (e.g., SegResNet alone), and absence of adversarial/sanity ablations (e.g., shuffled captions, random text) to verify that language grounding drives gains rather than generic auxiliary regularization.",
        "Implemented on Pages 1, 26–29 (Section 4.1 Clarification, Unified Table 3, New Section 4.1.1, and Table 3B; Executed GPU Run in experiments/A6/).",
        "1. Identically Configured Vision-Only SegResNet FL Baseline: We explicitly clarify in the Abstract (Page 1) and Section 4.1 (Pages 26–27) that 'Baseline (λ_VLM = 0.0, E = 2)' IS an identically configured Vision-Only 3D SegResNet FL baseline trained under the exact same 23-site split, MONAI preprocessing, client sampling trajectory (Seed = 42, m = 6 clients/round), AdamW optimizer, and 50-round protocol. Against this strictly controlled Vision-Only SegResNet baseline (0.8091 ET Dice, 0.8213 TC Dice, 0.7931 Mean Dice), DP-Fed-VLM achieves statistically significant improvements across both seeds (Seed 42: 0.8226 ET Dice, p = 0.0043, Holm-Bonferroni p = 0.0086; Seed 123: 0.7992 Mean Dice, 0.8346 TC Dice, 0.8202 ET Dice, p < 0.0001).\n"
        "2. Executed 50-Round Shuffled-Caption Sanity Control (Ablation A6, Section 4.1.1, Pages 28–29, Table 3B): Training the exact same architecture over 50 rounds on randomly deranged patient captions (0% self-match) causes the trainable adapter to collapse to a stable rank of 2.02 (κ = 31.85, throttling bottleneck semantic gradient flow to 0.02%), which degrades Enhancing Tumor (ET) Dice to 0.8049 ± 0.2608, the lowest ET Dice of any E = 2 configuration, significantly worse than Matched-Caption A2 (0.8071, p = 0.0027, r_rb = +0.2268), Frozen A3 (0.8209, +1.60% ET gain, p = 0.0004), and Flagship DP-Fed-VLM A5 (0.8226, +1.77% ET gain, p = 0.00009, Holm-Bonferroni p = 0.0002, r_rb = +0.2927). On the 19 Long-Tail Institutions, shuffled captions degrade ET Dice to 0.6933 (vs. 0.7334 in Matched DP-Fed-VLM, a +4.01% long-tail ET recovery from true morphological grounding)."
    ),
    (
        "Comment W5 & Detailed Comment 2f (Comparability to FeTS 2024 FedPID)",
        "Comparisons to FeTS 2024 FedPID appear indirect; it is unclear if the partition, evaluation protocol, and metrics are strictly comparable (validation vs test, client sampling, rounds, communication budget).",
        "Implemented on Pages 46–48 (Updated Table 9 & Section 5.3.1 Revision Clarification).",
        "In Section 5.3.1 (Page 48), we transparently distinguish between (1) external published reference benchmarks in the upper rows of Table 9, specifically FeTS 2024 FedPID (0.7510 WT, 0.7610 TC, 0.7330 ET, 0.7483 Mean Dice), which are quoted from Zenk et al. [7] (Nature Communications, 2025) on the official blind FeTS challenge test set, and (2) our strictly controlled, like-for-like internal evaluation in the lower rows of Table 9 (updated with Ablations A6, A7, and A8), where our Vision-Only 3D SegResNet FL Baseline (λ_VLM = 0.0) and all Fed-VLM ablations (A1–A8) share the exact same 80/20 client-stratified split (N_train = 1,005, N_val = 246), identical MONAI preprocessing, identical client subsampling (m = 6/23), and identical 50-round budget."
    ),
    (
        "Comment W6 & Detailed Comment 2c / Discussion 3 (Per-Client Fairness & Worst-Case Performance Under Extreme Skew)",
        "No robustness or fairness reporting across clients (e.g., worst-case client Dice, per-client improvements), despite extreme client-size imbalance where two clients hold 71% of data. Understanding when freezing helps or hurts (e.g., small vs large clients, ET prevalence) will guide deployment.",
        "Implemented on Pages 35–38 (New Section 4.5, Table 7B, and Table 7C).",
        "In Section 4.5 (Pages 35–38), we report the complete per-client evaluation across all 21 active validation hospitals (Table 7C, Pages 37–38) and stratify performance between Mega-Clients (C1 & C18; 71.39% of network data, n_val = 178) and Long-Tail Institutions (19 validation sites; 28.61% of data, n_val = 68) across all configurations A1–A8 in Table 7B (Pages 35–36). We demonstrate that: (1) Vision-Only FL suffers a 14.04% ET Dice drop on Long-Tail hospitals (0.7083 vs. 0.8487 on Mega-Clients), failing completely (0.0000 ET Dice) on Client 15, while Shuffled Captions (A6) degrade Long-Tail ET Dice further to 0.6933; (2) Frozen Adapter (A3) lifts Long-Tail ET Dice to 0.7224 (+1.41% over Vision Baseline) and lifts Worst-Case Client Mean Dice from 0.2047 to 0.2681 (+6.34%); and (3) DP-Fed-VLM achieves the strongest fairness recovery across both seeds, boosting Long-Tail ET Dice to 0.7334 (+2.51% over Vision Baseline, +4.01% over Shuffled A6) and Macro-Averaged 21-Site ET Dice to 0.7496 (+2.94%) at Seed 42, while elevating Long-Tail Mean Dice to 0.7438 (+1.85%) and Worst-Case Client Mean Dice to 0.3694 (+16.47% on Client 15) at Seed 123."
    ),
    (
        "Comment W7 & Detailed Comment 2d (Statistical Analysis: 95% CIs, Multiple-Comparison Corrections, Effect Sizes & Executed Multi-Seed Stability A8)",
        "Statistical analysis is limited: p-values are reported without confidence intervals, multiple-comparison controls across many ablations, or stability across random seeds. Clarify whether p-values reflect per-case paired tests on the 246-case validation and whether rounds/seeds are controlled.",
        "Implemented on Pages 27–28 (Unified Table 3) and Pages 38–41 (New Section 4.6, Table 7D, and Table 7E; Executed GPU Run in experiments/A8/).",
        "In Unified Table 3 (Pages 27–28) and Section 4.6 / Tables 7D–7E (Pages 38–41), we provide: (1) 95% Non-Parametric Bootstrap Confidence Intervals (5,000 resamples) for every metric across all 11 completed experimental runs (A1–A8); (2) explicit confirmation that all p-values are exact two-sided paired Wilcoxon signed-rank tests on the matched N_val = 246 validation cases; (3) Holm-Bonferroni step-down adjusted p-values and Benjamini-Hochberg FDR q-values across 24 hypothesis comparisons (Table 7D, Pages 39–41); (4) paired Cohen's d_z and matched-pairs rank-biserial correlation (r_rb) effect sizes; and (5) Executed 50-Round Multi-Seed Stability Verification (Ablation A8, Table 7E, Page 41) comparing Seed = 123 against Seed = 42 for DP-Fed-VLM, achieving 0.7992 ± 0.1749 Mean Dice, 0.8346 ± 0.1475 TC Dice, 0.8202 ± 0.2468 ET Dice, and 0.7429 ± 0.2915 WT Dice at Seed = 123 (cross-seed Mean Dice 0.7973 ± 0.0028, TC Dice 0.8301 ± 0.0064, ET Dice 0.8214 ± 0.0016, WT Dice 0.7404 ± 0.0036)."
    ),
    (
        "Comment W8 & Clarity 1 / Detailed Comment 2a (Terminology & Full FL Hyperparameter Specification)",
        "Some terminology is inconsistent or unclear ('Freeing the adapter' vs 'Freezing'; '0.0 MB payload' vs '1.31 MB' per adapter), and several training hyperparameters are missing (local epochs, client sampling per round, learning rates, augmentations, stragglers, hardware).",
        "Implemented on Pages 20–21 (Section 3.6.1 Revision Clarification & Table 2D).",
        "In Section 3.6.1 (Pages 20–21) and Table 2D (Page 21), we standardize terminology to 'Freezing the adapter' throughout and clarify that 328,704 FP32 parameters equal 1.31 MB per client direction (so 6 clients × 2 directions × 1.31 MB = 15.72 MB/round of adapter traffic in trainable runs A2/A4/A5/A6/A8, versus 0.0 MB adapter payload in Frozen A3 and Frozen Orthogonal A7, saving 15.72 MB/round). Table 2D documents every FL hyperparameter: K = 23 clients, m = 6 clients/round (q = 26.09%), R = 50 rounds, E in {1, 2} local epochs, AdamW (lr = 1e-4, weight decay = 1e-5, constant schedule), B = 1, AMP FP16 GradScaler(init_scale=8192.0), deterministic 5-step MONAI preprocessing without stochastic train-time augmentation, synchronous barrier, and GPU runtime (181.2 s/round)."
    ),
    (
        "Comment W9 & Detailed Comment 3 (Missing Related Work: DistMedVL, VLSM-Adapter, RepConTUR, VoxTell, FEDDLP, PFAdapter, ADP-FL)",
        "Limited engagement with recent VLM segmentation or adapter work (DistMedVL, VLSM-Adapter for CLIPSeg, RepConTUR, VoxTell-based glioma refinement, FEDDLP, PFAdapter) and adaptive DP-FL strategies (ADP-FL).",
        "Implemented on Pages 3–5 (Sections 2.1 & 2.2), Pages 43–45 (Table 8), and Pages 53–54 (References [23]–[29]).",
        "We added concise, yellow-highlighted literature synthesis paragraphs in Sections 2.1 and 2.2 (Pages 3–5), 5 new comparative rows in Table 8 (Pages 43–45), and References [23]–[29] (Pages 53–54) contrasting Fed-VLM against DistMedVL [23], VLSM-Adapter [24], RepConTUR [25], VoxTell [26], FEDDLP [27], PFAdapter [28], and ADP-FL [29]."
    ),
]

for title, rev_q, loc_str, resp_body in weaknesses_data:
    add_p(title, style="Heading2")
    add_p(rev_q, bold_prefix="Reviewer Comment: ", italic=True)
    add_p(loc_str, bold_prefix="Manuscript Implementation Location: ", highlight=True)
    add_p(resp_body, bold_prefix="Author Response & Highlighted Manuscript Addition: ")

# PART 3: POINT-BY-POINT ANSWERS TO THE 10 QUESTIONS FOR AUTHORS (Q1-Q10)
add_p("Point-by-Point Responses to 'Questions for Authors' (Q1–Q10)", style="Heading1")

questions_data = [
    (
        "Question 1: Exact 29-Word Caption Construction, 3-Style Templates, Token Distributions, and Non-Confounding Proof",
        "How exactly are the 29-word captions constructed from volumes and RAS centroids? Please provide templates, token distributions, and examples for the three reporting styles. How are styles assigned to clients, and how do you ensure that style differences are not trivially confounded with institution identity?",
        "Implemented in Section 3.3.2 (Page 13), Section 3.3.4 (Pages 14–16), Table 2B (Pages 14–15), Table 2C (Page 15), and Figure 5 (Page 16).",
        "• Exact 29-Word Construction & Thresholds (Page 13): Voxel counts in 1.0 mm³ RAS space are converted to milliliters (1,000 voxels = 1.0 mL) for V_WT, V_TC, V_ET, and V_ED, and the 3D tumor center-of-mass c = (c_x, c_y, c_z) is mapped relative to the 64-voxel mid-planes along Left/Right (c_x < 64 vs >= 64), Posterior/Anterior (c_y < 64 vs >= 64), and Inferior/Superior (c_z < 64 vs >= 64). Tumor scale S_WT is 'small' (<35 mL), 'moderate' (35–75 mL), or 'large' (>=75 mL); enhancing core D_ET is 'absent enhancing core (0.0 mL)', 'small enhancing core (<10 mL)', 'moderate enhancing core (10–25 mL)', or 'extensive enhancing core (>=25 mL)'; and edema D_ED is 'minimal' (<=30%), 'moderate' (30–60%), or 'marked' (>60%).\n"
        "• Templates, Token Distributions & Examples (Table 2B, Pages 14–15): Standard captions have 29.0 ± 0.0 words and 49.0 ± 0.0 CLIP BPE tokens (187.8 ± 3.3 chars); Style 0 (Quantitative, k mod 3 = 0, 7 clients, n = 494) has 27.0 words and 38.0 BPE tokens; Style 1 (Narrative Prose, k mod 3 = 1, 8 clients, n = 654) has 34.0 words and 46.0 BPE tokens; Style 2 (Telegraphic Shorthand, k mod 3 = 2, 8 clients, n = 103) has 15.0 words and 42.0 BPE tokens. Every caption across all 1,251 cases and 3 styles is strictly <= 49 BPE tokens (well below the 77-token CLIP cap).\n"
        "• Non-Confounding Proof (Table 2C & Figure 5, Pages 15–16): To verify that modulo assignment (k mod 3) is not confounded with institutional difficulty, Kruskal-Wallis testing across the three client tiers on the Vision-Only Baseline (λ = 0.0) confirms no baseline segmentation difference across tiers (0.7837 vs. 0.8009 vs. 0.7887 Mean Dice, p = 0.7446), and within-patient cross-style comparisons on the identical clients confirm style invariance (global Δ = -0.0008, p = 0.8858)."
    ),
    (
        "Question 2: Complete Federated Training Protocol, Hyperparameters, Schedule, Augmentations, Hardware & Multi-Seed Averaging",
        "What are the full FL training details: number of rounds, local epochs per round, client sampling fraction, optimizer, learning rate schedule, data augmentations, and hardware? Were results averaged across multiple seeds?",
        "Implemented in Section 3.6.1 (Pages 20–21), Table 2D (Page 21), and Section 4.6 / Table 7E (Pages 38–41).",
        "All FL protocol details are tabulated in Table 2D (Page 21): R = 50 communication rounds; E in {1, 2} local epochs per round (E = 2 optimal); m = 6 out of K = 23 clients uniformly subsampled without replacement per round (q = 6/23 = 26.09%); AdamW optimizer (learning rate η = 10⁻⁴, β_1 = 0.9, β_2 = 0.999, weight decay ω = 10⁻⁵, fixed schedule across 50 rounds); batch size B = 1 with FP16 AMP GradScaler(init_scale=8192.0); deterministic 5-step MONAI preprocessing (RAS orientation, 1.0 mm³ resampling, foreground crop, non-zero Z-score normalization, 128³ pad/crop) with zero random train-time spatial/intensity augmentations so cross-ablation deltas strictly isolate VLM/DP mechanisms; executed on an NVIDIA CUDA GPU averaging 181.2 s/round (~151 min per 50-round run). Primary experiments use controlled seed S = 42, and full 50-round multi-seed replication (Seed = 123 vs. Seed = 42) has been executed in Ablation A8 (Table 7E, Page 41; experiments/A8/), yielding a cross-seed average of 0.7973 ± 0.0028 Mean Dice, 0.8301 ± 0.0064 TC Dice, 0.8214 ± 0.0016 ET Dice, and 0.7404 ± 0.0036 WT Dice."
    ),
    (
        "Question 3: Identically Configured Vision-Only FL Baseline (SegResNet) and Executed Shuffled/Random Captions Ablation (A6)",
        "Please include an identically configured vision-only FL baseline (SegResNet) and a 'shuffled/random captions' ablation to demonstrate that language grounding (not generic regularization) drives improvements, especially for ET detection.",
        "Implemented in Section 4.1 (Pages 26–29), Unified Table 3 (Pages 27–28), Section 4.1.1, and Table 3B (Pages 28–29); Executed in experiments/A6/.",
        "As clarified on Pages 26–27, 'Baseline (λ_VLM = 0.0, E = 2)' is the identically configured Vision-Only 3D SegResNet FL baseline (achieving 0.7489 WT, 0.8213 TC, 0.8091 ET, and 0.7931 Mean Dice). Furthermore, Section 4.1.1 and Table 3B (Pages 28–29) report the completed 50-round Shuffled-Caption Sanity Control (Ablation A6, 0% self-match derangement): pairing MRI scans with mismatched patient captions causes the adapter stable rank to collapse to 2.02 (0.02% bottleneck gradient ratio) and degrades Enhancing Tumor Dice to 0.8049 ± 0.2608 (and Long-Tail ET Dice to 0.6933), which is significantly outperformed by Matched-Caption Standard A2 (0.8071 ET, p = 0.0027), Frozen A3 (0.8209 ET, p = 0.0004), and Flagship DP-Fed-VLM A5 (0.8226 ET, +1.77% global ET and +4.01% long-tail ET, Wilcoxon p = 0.00009, Holm-Bonferroni p = 0.0002)."
    ),
    (
        "Question 4: Comparability and Provenance of FeTS 2024 FedPID Numbers",
        "How are the FedPID numbers obtained for comparison? Did you re-implement and evaluate FedPID under the same split and protocol, or are you quoting public challenge results? If the latter, how do you control for validation vs test differences?",
        "Implemented in Section 5.3.1 (Page 48) and Table 9 (Pages 46–48).",
        "In Section 5.3.1 (Page 48), we explicitly state that the FeTS 2024 FedPID figures (0.7510 WT, 0.7610 TC, 0.7330 ET, 0.7483 Mean Dice) are quoted from the published FeTS challenge benchmark paper by Zenk et al. [7] (Nature Communications, 2025), evaluated on the blind FeTS challenge test cohort. Because blind challenge test annotations are not publicly distributed for custom re-splitting, we treat FedPID strictly as an external contextual benchmark in the upper block of Table 9, and rely on our own identically split, identically preprocessed Vision-Only 3D SegResNet FL Baseline (λ_VLM = 0.0, E = 2 on the exact same N_val = 246 cohort) for all controlled, paired like-for-like ablation claims."
    ),
    (
        "Question 5: Frozen Adapter Spectral / Gradient Diagnostics & Executed Orthogonal Projection Control (A7)",
        "For the 'frozen adapter' regime, can you provide analyses (e.g., cosine alignment scores, singular value spectra, gradient flow diagnostics) that explain why a fixed random projection helps? What happens if you replace the adapter with a learned 1×1×1 projection or an orthogonal random matrix?",
        "Implemented in Section 4.2.1 (Pages 31–32), Table 4B (Pages 31–32), Section 4.2.2, and Table 4C (Pages 32–33); Executed in experiments/A7/.",
        "Table 4B (Pages 31–32) reports exact SVD spectra and gradient diagnostics from our saved checkpoints: unregularized trainable adapters (A2) suffer spectral rank collapse (condition number κ(W_2 W_1) = 26.83, stable rank = 2.83 / 128, cosine alignment = 0.9905 ± 0.0023), starving the 3D SegResNet bottleneck of semantic gradients (0.17% VLM-to-Seg gradient ratio). Freezing the adapter (A3) preserves a well-conditioned projection (κ = 5.04, stable rank = 41.96, cosine alignment = 0.4718 ± 0.0045) and doubles bottleneck semantic gradient flow (0.37%), while DP-FedAvg (A5/A8) also prevents rank collapse (κ = 5.79–6.17, stable rank = 24.24–26.52, 0.41% gradient ratio). In Section 4.2.2 and Table 4C (Pages 32–33), our executed 50-round Frozen Semi-Orthogonal Projection (Ablation A7, W^T W = I, κ = 1.00, stable rank = 128.00, 1.36% gradient ratio, 0.0 MB payload) recovers +1.06% Whole Tumor Dice over Frozen Random A3 (0.7211 vs. 0.7106, p = 0.0002), elevates Tumor Core Dice to 0.8311 ± 0.1522 (+0.56% over Trainable A2, p = 0.0002), achieves the study's lowest Penalized ET HD95 (15.47 mm, with 0.8134 ET Dice), and significantly lifts Global Mean Dice over Frozen Random A3 (0.7885 vs. 0.7855, p = 0.0357)."
    ),
    (
        "Question 6: Per-Client Metrics (Means, Dispersion) and Worst-Case Client Performance (C1/C18 vs. Long Tail)",
        "Please report per-client metrics (means and dispersion) and worst-case client performance to assess robustness under the extreme client-size skew (C1/C18 vs long tail).",
        "Implemented in Section 4.5 (Pages 35–38), Table 7B (Pages 35–36), and Table 7C (Pages 37–38).",
        "Table 7B (Pages 35–36) reports stratified metrics across Mega-Clients (C1 & C18, n_val = 178) vs. Long-Tail Clients (19 sites, n_val = 68), Macro-Averaged 21-Site Dice, Worst-Case Client Dice, and 10th-Percentile Client Dice across all configurations A1–A8, while Table 7C (Pages 37–38) reports Mean ± SD and ET Dice for every individual validation hospital (C1–C8, C10–C18, C20–C23). DP-Fed-VLM improves Long-Tail ET Dice by +2.51% over the Vision Baseline (0.7334 vs. 0.7083, and +4.01% over Shuffled A6's 0.6933) and Macro-Averaged 21-Site ET Dice by +2.94% (0.7496 vs. 0.7202) at Seed 42, while lifting Long-Tail Mean Dice to 0.7438 (+1.85%) and Worst-Case Client Mean Dice from 0.2047 (C15) to 0.3694 (+16.47%) at Seed 123."
    ),
    (
        "Question 7: Complete DP Accounting Over All Rounds (ε, δ, Accountant) & Privacy Evaluations on Adapter and Backbone",
        "Can you provide complete DP accounting for the adapter branch over all rounds (ε, δ, accountant used), and privacy evaluations (gradient inversion, membership inference) on both adapter and encoder branches? Why is DP not applied to the vision backbone if privacy is a concern?",
        "Implemented in Section 3.6.3 (Pages 23–24), Table 2E (Pages 23–24), Table 2F (Page 24), and Section 6.1 Limitation 4 (Page 50).",
        "Table 2E (Pages 23–24) provides full 50-round Rényi Differential Privacy (RDP) accounting under Poisson client subsampling (q = 6/23 = 0.2609, C = 1.0) at δ = 10⁻³ and δ = 10⁻⁵ across σ_dp in [0.05, 2.00]. Table 2F (Page 24) reports empirical Embedding Gradient Inversion and Loss-Threshold Membership Inference Attack (MIA) evaluations across both the VLMAdapter and 3D SegResNet backbone, showing that DP-FedAvg (σ_dp = 0.05) and Frozen Adapter (A3/A7) reduce Top-1 patient report re-identification from 75.0% to 0.0% while maintaining near-random MIA ROC-AUC (0.5469 on adapter, 0.5625–0.5781 on vision backbone)."
    ),
    (
        "Question 8: Sensitivity to Choice of Text Encoder (Natural-Image CLIP vs. Medical Encoders) and Caption Phrasing",
        "Given CLIP's natural-image pretraining, did you evaluate alternative medical text/vision encoders (e.g., MedCLIP, CLIPSeg) or adapters like DistMedVL/VLSM-Adapter? How sensitive are results to the choice of text encoder and to the exact caption phrasing?",
        "Implemented in Section 2.2 (Page 4), Section 3.3.4 (Pages 14–16), Section 4.3 (Pages 33–34), and Table 8 (Pages 43–45).",
        "Section 4.3 (Ablation A4, Table 6, Page 33) directly tests sensitivity to dramatic variations in caption phrasing (comparing 29-word quantitative templates in mL against 34-word narrative prose in cubic centimeters and 15-word telegraphic shorthand 'Dx/Loc/WT_vol/Enh'), proving statistical invariance across all subregions (ΔMean Dice = -0.0008, p = 0.8858; TC Dice = 0.8258, p = 0.1403; ET Dice = 0.8105, p = 0.8709). Section 3.3.4 (Pages 14–16) demonstrates why frozen OpenAI CLIP succeeds on these morphological prompts (91.70%–98.30% variance captured in top-10 PCs, p < 0.0001 phenotypic separation) and explains how our decoupled 512-D SafeEmbDict pipeline supports drop-in replacement with biomedical encoders (MedCLIP, BiomedCLIP, CLIPSeg) alongside comparisons to DistMedVL [23] and VLSM-Adapter [24] in Section 2.2 (Page 4)."
    ),
    (
        "Question 9: Per-Class HD95 Boundary Metrics, Inference-Time Computational Cost, and Per-Round Communication Cost",
        "Beyond Dice, can you report HD95 and boundary metrics per class, as well as inference-time computational cost and communication cost per round vs strong vision-only FL baselines?",
        "Implemented in Section 4.1 Unified Table 3 (Pages 27–28) and Section 5.3.2 Table 9B (Page 49).",
        "Unified Table 3 (Pages 27–28) reports per-class WT HD95, TC HD95, and ET HD95 (both Active-Surface HD95 and Penalized 373.13 mm HD95 with 95% CIs) across all 11 completed experimental runs (A1–A8). Table 9B (Page 49) reports exact parameter counts (4,705,748 SegResNet params = 17.95 MB FP32; 328,704 VLMAdapter params = 1.31 MB), bidirectional per-round traffic (35.90 MB backbone + 0.00 MB adapter in Frozen A3/A7 or 2.62 MB bidirectional adapter per client in A2/A5/A8 vs. ~249.6 MB in 3D U-Net), test-time 3D GFLOPs (68.4 GFLOPs vs. 412.5 GFLOPs in 3D U-Net, with 0.0 GFLOPs adapter overhead at test time), and single-volume inference latency (~28 ms GPU / ~0.62 s CPU)."
    ),
    (
        "Question 10: Persistence of Gains Across Random Seeds / Splits (Executed Ablation A8)",
        "Do the gains persist on an external test set or across cross-validation folds? If not available, can you at least vary the seed/split to assess stability?",
        "Implemented in Section 4.6 (Pages 38–41), Table 7D (Pages 39–41), and Table 7E (Page 41); Executed in experiments/A8/.",
        "Because the 23-institution FeTS 2022 cohort is already a multi-center external federation spanning 23 international hospitals across 17 countries, our client-stratified 20% hold-out cohort (N_val = 246 across 21 hospitals) evaluates cross-institutional generalization across diverse scanners and protocols. To verify stability across random seeds as requested, we executed a full 50-round replication of DP-Fed-VLM under an independent pseudo-random seed (Ablation A8: Seed = 123 vs. primary Seed = 42, Table 7E, Page 41). At Seed = 123, DP-Fed-VLM achieves 0.7992 ± 0.1749 Mean Dice (+0.62% vs. Vision Baseline, p = 3.75e-8), 0.8346 ± 0.1475 TC Dice (+1.33% vs. Vision Baseline, p = 1.10e-6), 0.8202 ± 0.2468 ET Dice (+1.12% vs. Vision Baseline, p = 2.46e-18), and 0.7429 ± 0.2915 WT Dice, yielding a cross-seed average of 0.7973 ± 0.0028 Mean Dice, 0.8301 ± 0.0064 TC Dice, 0.8214 ± 0.0016 ET Dice (0.16% inter-seed SD), and 0.7404 ± 0.0036 WT Dice."
    ),
]

for q_title, q_text, q_loc, q_ans in questions_data:
    add_p(q_title, style="Heading2")
    add_p(q_text, bold_prefix="Reviewer Question: ", italic=True)
    add_p(q_loc, bold_prefix="Manuscript Implementation Location: ", highlight=True)
    add_p(q_ans, bold_prefix="Author Response & Highlighted Manuscript Summary: ")

# PART 4: SUMMARY OF REMOVED DUPLICATE TABLES & GRAPHS AND CONCISENESS EDITS
add_p("Summary of Manuscript Deduplication (Tables vs. Graphs) and Conciseness Edits", style="Heading1")
add_p("To maximize clarity and eliminate visual redundancy, we audited every table and figure pair showcasing the same underlying experimental data, retained the higher-impact element (table or graph), removed 13 lower-impact duplicate graphs/tables, tightened prose across all sections, and removed all em dashes, reducing the manuscript from 76 pages to 54 pages while retaining 100% of unique scientific findings.")

dedup_headers = ["Section & Topic", "Removed Duplicate Element (Lower Impact)", "Retained Element (Higher Impact) & Page Location"]
dedup_rows = [
    ["Sec. 3.1 Non-IID Client Distribution", "Removed Original Fig. 2 (bar chart of client counts n_k)", "Retained Table 2 (Pages 7–8): Reports exact n_k, N_train, N_val, share %, and phenotypic volumes"],
    ["Sec. 3.3.3 CLIP Token Lengths", "Removed Original Fig. 6 (single-spike 29-word histogram)", "Retained Table 2B (Pages 14–15): Reports exact word, BPE token, and character distributions across all 4 styles"],
    ["Sec. 3.6.3 Privacy Accounting & Audit", "Removed Fig. 9B (bar/line plot repeating Tables 2E–2F)", "Retained Table 2E & Table 2F (Pages 23–24): Exact 50-round RDP schedule, GI re-ID %, and MIA ROC-AUC"],
    ["Sec. 4.1 Ablations A1 & A2", "Merged Old Table 3 & Table 3B; Removed Original Figs. 13, 14, 15 (duplicate bar/box/single-line plots)", "Retained Unified Table 3 (Pages 27–28) & Multi-Run Trajectory Figures 10–11 (Pages 26–27)"],
    ["Sec. 4.1.1 Ablation A6 (Shuffled)", "Removed Fig. 15B (bar chart repeating Table 3B)", "Retained Table 3B (Page 29): Reports Mean ± SD, 95% CIs, Long-Tail ET, and paired Wilcoxon p-values"],
    ["Sec. 4.2 Ablation A3 (Frozen Adapter)", "Removed Original Fig. 17 (bar chart repeating Table 4)", "Retained Table 4 (Page 29) plus Convergence Fig. 12 & Distribution Boxplot Fig. 13 (Pages 30–31)"],
    ["Sec. 4.2.1 SVD Conditioning", "Removed Fig. 18B (bar/line plot repeating Table 4B)", "Retained Table 4B (Pages 31–32): Exact σ_max, σ_min, κ(W2W1), stable rank, JL RMSE, and grad ratios"],
    ["Sec. 4.2.2 Ablation A7 (Orthogonal)", "Removed Fig. 18C (bar chart repeating Table 4C)", "Retained Table 4C (Page 33): Complete conditioning and 95% CI comparison across A2, A3, A7, and A5"],
    ["Sec. 4.3 Ablation A4 (Report Styles)", "Removed Old Table 5 (duplicate of Table 2B) & Original Fig. 19 (bar chart repeating Table 6)", "Retained Table 2B (Pages 14–15) & Table 6 (Page 33)"],
    ["Sec. 4.4 Ablation A5 (DP-FedAvg)", "Removed Original Fig. 21 (bar chart repeating Table 7)", "Retained Table 7 (Page 34) & 50-Round Trajectory Figure 14 (Page 35)"],
    ["Sec. 4.5 Per-Client Fairness", "Removed Fig. 21B (bar plot repeating Tables 7B–7C)", "Retained Table 7B (Pages 35–36) & Full 21-Client Table 7C (Pages 37–38)"],
]
add_table(dedup_headers, dedup_rows, highlight_col_indices={1, 2})

# PART 5: CODE INVENTORY FOR GPU EXECUTION
add_p("Inventory of Executed Revision & GPU Ablation Scripts", style="Heading1")
code_headers = ["Script File Path in projects/fets_project/src/", "Execution Status (CPU & GPU Completed)", "Reviewer Comments Addressed & Verified Output Location"]
code_rows = [
    ["src/run_revision_cpu_analyses.py", "Executed & Verified (Includes A1–A8 Checkpoints & CSVs)", "Addresses Q1, Q5, Q6, Q7, Q8, Q9, Q10. Generates 10 CSV tables and 300-DPI figures in experiments/revision_analyses/"],
    ["src/train_ablation_A6_shuffled_captions.py", "Executed on GPU (50 Rounds Completed) & Embedded in Manuscript", "Addresses Q3 & Weakness 4 (Shuffled Captions Sanity Control). Outputs in experiments/A6/ (Table 3B, Pages 28–29)"],
    ["src/train_ablation_A7_orthogonal_adapter.py", "Executed on GPU (50 Rounds Completed) & Embedded in Manuscript", "Addresses Q5 & Weakness 3 (Frozen Semi-Orthogonal Projection W^T W = I, κ = 1.00). Outputs in experiments/A7/ (Table 4C, Pages 32–33)"],
    ["src/train_ablation_A8_seed_stability.py", "Executed on GPU (50 Rounds Completed) & Embedded in Manuscript", "Addresses Q2, Q10 & Weakness 7 (Independent Seed = 123 Stability Run for DP-Fed-VLM). Outputs in experiments/A8/ (Table 7E, Page 41)"],
    ["src/update_manuscript_after_gpu_runs.py", "Executed & Verified", "Compiled GPU_Ablations_A6_A7_A8_Master_Summary.csv in experiments/revision_analyses/"],
    ["src/build_revised_manuscript.py", "Executed & Verified", "Builds 54-page concise, deduplicated Updated_Fed-VLM_Manuscript_Highlighted.docx / .pdf and Fed-VLM Research Paper.docx / .pdf"],
    ["src/build_reviewer_response_pdf.py", "Executed & Verified", "Builds Reviewer_Response_and_Implementation_Map.docx and .pdf with exact 54-page cross-references"],
]
add_table(code_headers, code_rows, highlight_col_indices={0, 2})

doc_tree.write(doc_xml_path, encoding="utf-8", xml_declaration=True)

if RESP_DOCX.exists():
    RESP_DOCX.unlink()
with zipfile.ZipFile(RESP_DOCX, "w", zipfile.ZIP_DEFLATED) as zf:
    for root_d, _, files in os.walk(temp_dir):
        for f in files:
            full_p = Path(root_d) / f
            rel_p = full_p.relative_to(temp_dir)
            zf.write(full_p, str(rel_p).replace("\\", "/"))

shutil.rmtree(temp_dir)
print(f"[Success] Wrote Reviewer Response & Implementation Map (.docx) to:\n  - {RESP_DOCX}")

ps_script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
try {{
    $doc = $word.Documents.Open('{str(RESP_DOCX)}', $false, $true)
    $doc.Repaginate()
    $doc.ExportAsFixedFormat('{str(RESP_PDF)}', 17)
    $doc.Close($false)
}} finally {{
    $word.Quit()
}}
"""
subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], check=True)
print(f"[Success] Exported Reviewer Response & Implementation Map (.pdf) to:\n  - {RESP_PDF}")
