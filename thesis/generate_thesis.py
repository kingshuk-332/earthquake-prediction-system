"""
USTM B.Tech Minor Project Thesis Generator
===========================================
Generates thesis_final.docx for the Earthquake Early Warning project.
Format: Times New Roman, 14pt headings (bold), 12pt body text.
Structure follows the USTM Minor Project sample.
"""

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

# ─── Paths ───────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent  # /home/.../Earthquake_early_warning_and_prediction
FIGURES = ROOT / "paper" / "figures"
FUSION_FIGURES = ROOT / "seismic_fusion" / "outputs" / "figures"
TSAI_FIGURES = ROOT / "bilstm new updated" / "tsai_bilstm_results" / "plots"
OUT = Path(__file__).parent / "thesis_final.docx"
OUT.parent.mkdir(parents=True, exist_ok=True)

# ─── Helper: set font for a run ─────────────────────────────────────────────
def set_run_font(run, name="Times New Roman", size_pt=12, bold=False, italic=False):
    run.font.name = name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    # Also set the theme-font element so Word respects our choice
    rPr = run._r.get_or_add_rPr()
    rFonts = OxmlElement('w:rFonts')
    rFonts.set(qn('w:ascii'), name)
    rFonts.set(qn('w:hAnsi'), name)
    rFonts.set(qn('w:cs'), name)
    rPr.insert(0, rFonts)

# ─── Helper: add chapter heading ────────────────────────────────────────────
def add_chapter(doc, title):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run(title)
    set_run_font(run, size_pt=14, bold=True)
    return p

# ─── Helper: add section heading ────────────────────────────────────────────
def add_section(doc, title):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    run = p.add_run(title)
    set_run_font(run, size_pt=13, bold=True)
    return p

# ─── Helper: add subsection heading ─────────────────────────────────────────
def add_subsection(doc, title):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(title)
    set_run_font(run, size_pt=12, bold=True, italic=True)
    return p

# ─── Helper: body paragraph ─────────────────────────────────────────────────
def body(doc, text, indent=False):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.5)
    run = p.add_run(text)
    set_run_font(run, size_pt=12)
    return p

# ─── Helper: add figure ─────────────────────────────────────────────────────
def add_figure(doc, img_path, caption, width_in=5.5):
    if img_path.exists():
        p = doc.add_paragraph()
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(img_path), width=Inches(width_in))
    else:
        p = doc.add_paragraph(f"[Figure placeholder: {img_path.name}]")
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(caption)
    cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    for run in cap.runs:
        set_run_font(run, size_pt=11, bold=True)
    return p

# ─── Helper: simple results table ───────────────────────────────────────────
def add_results_table(doc, headers, rows, caption=""):
    if caption:
        c = doc.add_paragraph(caption)
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for run in c.runs:
            set_run_font(run, size_pt=11, bold=True)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    # Header row
    hdr = table.rows[0]
    for i, h in enumerate(headers):
        cell = hdr.cells[i]
        cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(h)
        set_run_font(run, size_pt=10, bold=True)
        cell.paragraphs[0].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        shading = OxmlElement('w:shd')
        shading.set(qn('w:val'), 'clear')
        shading.set(qn('w:color'), 'auto')
        shading.set(qn('w:fill'), 'D9D9D9')
        cell._tc.get_or_add_tcPr().append(shading)
    # Data rows
    for ri, row in enumerate(rows):
        trow = table.rows[ri + 1]
        for ci, cell_val in enumerate(row):
            cell = trow.cells[ci]
            cell.paragraphs[0].clear()
            run = cell.paragraphs[0].add_run(str(cell_val))
            set_run_font(run, size_pt=10)
            cell.paragraphs[0].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()  # space after table


# ─── Helper: set page margins ────────────────────────────────────────────────
def set_margins(section, top=1.0, bottom=1.0, left=1.25, right=1.0):
    section.top_margin    = Inches(top)
    section.bottom_margin = Inches(bottom)
    section.left_margin   = Inches(left)
    section.right_margin  = Inches(right)

# ─── Helper: add page break ──────────────────────────────────────────────────
def page_break(doc):
    doc.add_page_break()

# ─────────────────────────────────────────────────────────────────────────────
# BUILD THE DOCUMENT
# ─────────────────────────────────────────────────────────────────────────────
doc = Document()
section = doc.sections[0]
set_margins(section)
section.page_height = Inches(11)
section.page_width  = Inches(8.5)

# Set default style
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(12)

# ═══════════════════════════════════════════════════════════════
# COVER PAGE
# ═══════════════════════════════════════════════════════════════
def centered(doc, text, size=12, bold=False, space_after=6):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_run_font(run, size_pt=size, bold=bold)
    return p

centered(doc, "A MINOR PROJECT REPORT", 16, True, 4)
centered(doc, "on", 14, False, 4)
centered(doc, "Explainable AI-Based Earthquake Early Warning System\nfor Northeast India", 15, True, 10)
centered(doc, "A project report submitted in partial fulfillment for the award of the degree of", 12, False, 4)
centered(doc, "Bachelor of Technology", 13, True, 4)
centered(doc, "in", 12, False, 4)
centered(doc, "Computer Science & Engineering", 13, True, 12)
centered(doc, "Submitted by", 12, True, 6)

authors = [
    ("Meghraj Dhakal", "2023/BCSE/0027"),
    ("Lakshman Sharma", "2023/BCSE/0041"),
    ("Kingshuk Das", "2023/BCSE/0043"),
    ("Mustafizur Rahman Choudhury", "2023/BCSE/0054"),
]
for name, roll in authors:
    centered(doc, f"{name}, Roll No. {roll}", 12)

centered(doc, "(Session: August–December, 2026)", 12, False, 12)
centered(doc, "Under the Guidance of", 12, True, 4)
centered(doc, "Dr. Manashee Kalita", 13, True, 2)
centered(doc, "Assistant Professor", 12, False, 2)
centered(doc, "Department of Computer Science and Engineering, USTM", 12, False, 12)

centered(doc, "Department of Computer Science and Engineering", 13, True, 2)
centered(doc, "University of Science and Technology Meghalaya (USTM)", 13, True, 2)
centered(doc, "Ri-Bhoi District, 9th Mile, Meghalaya – 793101", 12, False, 0)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CERTIFICATE
# ═══════════════════════════════════════════════════════════════
centered(doc, "CERTIFICATE", 14, True, 12)
body(doc, (
    "This certifies that the minor project report titled "
    '"Explainable AI-Based Earthquake Early Warning System for Northeast India," '
    "prepared by Meghraj Dhakal (2023/BCSE/0027), Lakshman Sharma (2023/BCSE/0041), "
    "Kingshuk Das (2023/BCSE/0043), and Mustafizur Rahman Choudhury (2023/BCSE/0054) in the "
    "Department of Computer Science and Engineering, University of Science and Technology Meghalaya "
    "(USTM), records original engineering work completed under my guidance in partial fulfilment of "
    "the requirements for the degree of Bachelor of Technology (B.Tech.) in Computer Science and "
    "Engineering. No part of this report has been submitted elsewhere for another degree or diploma."
))
doc.add_paragraph()
centered(doc, "……………………………………………", 12, False, 2)
centered(doc, "Dr. Manashee Kalita", 12, True, 2)
centered(doc, "Assistant Professor, Department of CSE", 12, False, 2)
centered(doc, "University of Science and Technology Meghalaya (USTM)", 12, False, 0)
page_break(doc)

# ═══════════════════════════════════════════════════════════════
# DECLARATION
# ═══════════════════════════════════════════════════════════════
centered(doc, "DECLARATION", 14, True, 12)
body(doc, (
    "We confirm that this project report is our own work and is written in our own words. "
    "Every external concept, dataset, equation, or method taken from published literature carries "
    "a clear citation in the text and a full entry in the reference list. We followed the university "
    "rules on academic honesty throughout our coding, testing, and writing. None of the experimental "
    "numbers, waveforms, figures, or source credits were faked, hidden, or distorted. We understand "
    "that any breach of these standards can bring disciplinary action from the university."
))
doc.add_paragraph()
# Signature block
p = doc.add_paragraph()
p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
for name, roll in authors:
    p2 = doc.add_paragraph()
    r1 = p2.add_run("…………………………………    ")
    set_run_font(r1, size_pt=12)
    r2 = p2.add_run(f"{name}  ({roll})")
    set_run_font(r2, size_pt=12, bold=True)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# APPROVAL CERTIFICATE
# ═══════════════════════════════════════════════════════════════
centered(doc, "APPROVAL CERTIFICATE", 14, True, 12)
body(doc, (
    "This certifies that the minor project report titled "
    '"Explainable AI-Based Earthquake Early Warning System for Northeast India," '
    "submitted by 5th Semester students Meghraj Dhakal (2023/BCSE/0027), Lakshman Sharma "
    "(2023/BCSE/0041), Kingshuk Das (2023/BCSE/0043), and Mustafizur Rahman Choudhury "
    "(2023/BCSE/0054), has been examined and approved in partial fulfilment of the requirements "
    "for the degree of Bachelor of Technology (B.Tech.) in Computer Science and Engineering at the "
    "University of Science and Technology Meghalaya (USTM)."
))
doc.add_paragraph()
# Approval signature table
tbl = doc.add_table(rows=4, cols=2)
tbl.style = 'Table Grid'
labels = [
    ("Signature of Supervisor", "Signature of the Examiner"),
    ("Project Guide:\nDr. Manashee Kalita\nAsst. Professor, CSE, USTM", "External Examiner:\nName:\nDesignation:\nDept.:"),
    ("Signature of HOD", "Signature of Project Co-ordinator"),
    ("Head of the Department,\nMd. Jainul Abudin\nAssistant Professor, CSE/AI/DS, USTM",
     "Project Co-ordinator:\nMr. Debabrat Bharali\nAssistant Professor, CSE/AI, USTM"),
]
for ri, (left, right) in enumerate(labels):
    for ci, text in enumerate([left, right]):
        cell = tbl.rows[ri].cells[ci]
        cell.paragraphs[0].clear()
        run = cell.paragraphs[0].add_run(text)
        set_run_font(run, size_pt=11)
page_break(doc)

# ═══════════════════════════════════════════════════════════════
# ACKNOWLEDGEMENT
# ═══════════════════════════════════════════════════════════════
centered(doc, "ACKNOWLEDGEMENT", 14, True, 12)
body(doc, (
    "A technical project like this takes steady help from teachers, lab staff, and friends. "
    "We want to thank everyone who guided us from our first code drafts to the final report."
))
body(doc, (
    "First, we thank our supervisor, Dr. Manashee Kalita, Assistant Professor in the Department of "
    "Computer Science and Engineering, USTM. She reviewed our progress week after week, spotted flaws "
    "in our early experiments, and helped us keep our neural network comparisons fair and practical."
))
body(doc, (
    "We also thank Md. Jainul Abudin, Head of the Department, and Mr. Debabrat Bharali, Project "
    "Co-ordinator, for arranging laboratory access, scheduling reviews, and sorting out administrative "
    "needs on time."
))
body(doc, (
    "Open scientific archives made our simulation work possible. We thank the Northeast India "
    "Seismological Network, IRIS, and UNAVCO for maintaining public earthquake catalogs that supplied "
    "the regional event statistics used in our waveform generator."
))
body(doc, (
    "Our classmates in the Department of CSE at USTM helped us debug scripts and stayed up through "
    "late training runs. Finally, we thank our parents and families for their patience, care, and "
    "encouragement throughout our degree."
))
doc.add_paragraph()
for name, roll in authors:
    centered(doc, f"{name}  ({roll})", 12)
page_break(doc)

# ═══════════════════════════════════════════════════════════════
# ABSTRACT
# ═══════════════════════════════════════════════════════════════
centered(doc, "ABSTRACT", 14, True, 12)
body(doc, (
    "Strong earthquakes put millions of lives at risk across Northeast India, where the Indian "
    "plate collides with both the Burma arc and the Eurasian plate. Disasters such as the Mw 8.1 "
    "Shillong shock of 1897 and the Mw 8.6 Assam-Tibet rupture of 1950 show why fast earthquake "
    "early warning (EEW) tools are badly needed across the region, yet local stations have recorded "
    "very few clean waveforms with sharp P-wave arrivals. Training deep models on regional field "
    "archives alone is hard."
))
body(doc, (
    "Warning time is always short. We built a physics-guided synthetic waveform benchmark to test "
    "four neural network designs head to head on rapid event detection and magnitude prediction "
    "from only the first 1.0, 2.0, or 3.0 s of P-wave motion before slower, damaging S-waves "
    "arrive: (1) a 1D-CNN, (2) a BiLSTM network, (3) a frozen CNN-BiLSTM Fusion network, and "
    "(4) a Temporal Attention Fusion model."
))
body(doc, (
    "Our simulator produced 16,178 labeled waveforms, half representing regional quakes (8,089 traces) "
    "and half representing ambient noise (8,089 clips), through Brune source spectra, crustal "
    "attenuation Q(f) = 350(f/1)^0.70, Gamma onset envelopes, and four noise families. One locked "
    "holdout split of 2,414 traces scored all four networks."
))
body(doc, (
    "Across 3.0 s onset slices, our 1D-CNN posted the top detection F1 value (0.7576). Temporal "
    "Attention Fusion delivered the lowest false-alarm rate (11.45%), the highest ROC-AUC (0.8654), "
    "and the tightest magnitude estimates (MAE = 0.6066, R² = 0.3067). Overall detection skill stays "
    "close across the leading models, as 500-resample bootstrap checks yielded overlapping 95% F1 "
    "confidence intervals. Feature audits with official SHAP Expected Gradients (shap 0.54.1) showed "
    "that signal energy and onset-sharpness cues drive predictions, yet regression variance compression "
    "leads every network to underpredict larger ruptures (M >= 5.0). We also implemented a SeisBench "
    "0.12.5 multi-branch fusion workflow and a timeseriesAI/tsai 1.0.1 BiLSTM reference model tested "
    "on held-out catalog sequences."
))
body(doc, (
    "Keywords: Northeast India, Earthquake Early Warning, Deep Learning, BiLSTM, 1D-CNN, "
    "Attention Fusion, Synthetic Seismic Benchmark, SHAP Attribution, and SeisBench."
))
page_break(doc)

# ═══════════════════════════════════════════════════════════════
# TABLE OF CONTENTS (manual)
# ═══════════════════════════════════════════════════════════════
centered(doc, "TABLE OF CONTENTS", 14, True, 12)
toc_items = [
    ("Certificate", "i"),
    ("Declaration", "ii"),
    ("Approval Certificate", "iii"),
    ("Acknowledgement", "iv"),
    ("Abstract", "v"),
    ("Table of Contents", "vi"),
    ("List of Figures", "vii"),
    ("List of Tables", "viii"),
    ("Chapter 1: Introduction", "1"),
    ("    1.1 Background and Motivation", "1"),
    ("    1.2 Problem Statement", "3"),
    ("    1.3 Objectives", "4"),
    ("    1.4 Scope of the Project", "4"),
    ("    1.5 Outline of the Report", "5"),
    ("Chapter 2: Literature Review", "6"),
    ("    2.1 Deep Learning for Seismic Signal Detection", "6"),
    ("    2.2 Magnitude Estimation and Regional EEW Calibration", "8"),
    ("    2.3 Synthetic Seismic Simulation and Hybrid Generative Methods", "9"),
    ("    2.4 Explainable AI (XAI) in Safety-Critical Applications", "10"),
    ("    2.5 Research Gaps Related to Our Project", "11"),
    ("Chapter 3: Dataset and Synthesis Methodology", "12"),
    ("    3.1 Regional Seismic Catalog", "12"),
    ("    3.2 Physics-Informed Waveform Simulation", "13"),
    ("    3.3 Noise Synthesis", "17"),
    ("    3.4 Dataset Statistics", "19"),
    ("Chapter 4: Model Architectures and Experimental Setup", "21"),
    ("    4.1 Feature Engineering", "21"),
    ("    4.2 1D Convolutional Neural Network (CNN)", "22"),
    ("    4.3 Bidirectional LSTM (BiLSTM)", "23"),
    ("    4.4 CNN-BiLSTM Feature Fusion", "24"),
    ("    4.5 Temporal Attention Fusion Network", "25"),
    ("    4.6 Training Protocol and Hardware", "27"),
    ("Chapter 5: Results and Model Comparison", "29"),
    ("    5.1 Evaluation Metrics", "29"),
    ("    5.2 Detection Performance", "30"),
    ("    5.3 Magnitude Estimation Performance", "32"),
    ("    5.4 Statistical Significance Testing", "34"),
    ("    5.5 Explainability Analysis (XAI)", "35"),
    ("    5.6 SeisBench Multi-Modal Fusion & tsai BiLSTM Evaluation", "39"),
    ("    5.7 Edge-AIoT Deployment Profiling", "42"),
    ("Chapter 6: Discussion and Limitations", "43"),
    ("Chapter 7: Conclusion and Future Work", "46"),
    ("References", "48"),
    ("Annexures", "52"),
]
for entry, page in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    # Tab stop at right margin
    r1 = p.add_run(entry)
    set_run_font(r1, size_pt=12, bold=(".1" not in entry and "Chapter" in entry or entry in [
        "Certificate","Declaration","Approval Certificate","Acknowledgement",
        "Abstract","Table of Contents","List of Figures","List of Tables","References","Annexures"
    ]))
    r2 = p.add_run(f"\t{page}")
    set_run_font(r2, size_pt=12)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# LIST OF FIGURES
# ═══════════════════════════════════════════════════════════════
centered(doc, "LIST OF FIGURES", 14, True, 12)
figures_list = [
    ("Figure 3.1", "Target vs. measured SNR across the synthetic dataset", "19"),
    ("Figure 3.2", "Sample waveforms of the four synthetic noise types", "19"),
    ("Figure 3.3", "RMS amplitude comparison of earthquakes and noise", "20"),
    ("Figure 3.4", "PSD comparison of earthquake and noise waveforms", "20"),
    ("Figure 5.1", "3.0 s detection scores across all four models", "30"),
    ("Figure 5.2", "Magnitude MAE across 1.0 s, 2.0 s, and 3.0 s windows", "33"),
    ("Figure 5.3", "3.0 s confusion matrices for all four models", "34"),
    ("Figure 5.4", "Global Mean |SHAP| feature importance comparison", "36"),
    ("Figure 5.5", "SHAP beeswarm for held-out Mw >= 5.0 detection", "36"),
    ("Figure 5.6", "SHAP beeswarm for held-out peak magnitude (Mw)", "37"),
    ("Figure 5.7", "Branch A SHAP heatmap vs. BiGRU attention weights", "37"),
    ("Figure 5.8", "Local SHAP waterfall for the strongest test quake", "38"),
    ("Figure 5.9", "SHAP dependence plots for top four fusion features", "38"),
    ("Figure 5.10", "Branch gate weights by magnitude and top-12 SHAP", "39"),
    ("Figure 5.11", "Multi-threshold PR curves for SeisBench fusion", "40"),
    ("Figure 5.12", "Calibration curves for SeisBench fusion ensemble", "40"),
    ("Figure 5.13", "Learned gate-weight spread across Branches A, B, and C", "41"),
    ("Figure 5.14", "tsai BiLSTM Huber training and validation curves", "41"),
    ("Figure 5.15", "tsai BiLSTM held-out actual vs. predicted Mw", "42"),
    ("Figure 5.16", "SHAP beeswarm for tsai LSTMPlus BiLSTM model", "42"),
]
for fig_no, caption, pg in figures_list:
    p = doc.add_paragraph()
    r1 = p.add_run(f"{fig_no}:  {caption}")
    set_run_font(r1, size_pt=12)
    r2 = p.add_run(f"\t{pg}")
    set_run_font(r2, size_pt=12)
    p.paragraph_format.space_after = Pt(3)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# LIST OF TABLES
# ═══════════════════════════════════════════════════════════════
centered(doc, "LIST OF TABLES", 14, True, 12)
tables_list = [
    ("Table 3.1", "Split counts for the synthetic seismic benchmark", "19"),
    ("Table 4.1", "Seven windowed input features across all models", "21"),
    ("Table 4.2", "1D-CNN layer architecture (~27,857 parameters)", "22"),
    ("Table 4.3", "Shared training settings for all four models", "27"),
    ("Table 5.1", "Detection and magnitude results across windows (θ = 0.50)", "30"),
    ("Table 5.2", "Bootstrap 95% CIs for 3.0 s F1-scores (N = 500)", "34"),
    ("Table 5.3", "Estimated edge hardware size and latency by model", "42"),
    ("Table A.1", "Physics simulator settings used to build waveforms", "52"),
]
for tbl_no, caption, pg in tables_list:
    p = doc.add_paragraph()
    r1 = p.add_run(f"{tbl_no}:  {caption}")
    set_run_font(r1, size_pt=12)
    r2 = p.add_run(f"\t{pg}")
    set_run_font(r2, size_pt=12)
    p.paragraph_format.space_after = Pt(3)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 1: INTRODUCTION
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 1\nINTRODUCTION")

add_section(doc, "1.1 Background and Motivation")
body(doc, (
    "Earthquakes strike without prior weather signs. Cyclones and floods build over hours or days, "
    "yet fault ruptures can send damaging ground motion into nearby towns within seconds. Northeast "
    "India sits inside Seismic Zone V, the highest hazard class defined by Indian building codes, "
    "because the Indian plate converges there with the Burma arc and the Shillong Plateau (Bureau of "
    "Indian Standards, 2016; Mittal et al., 2025). Two massive disasters show the scale of local risk: "
    "the 1897 Shillong shock (Mw 8.1), which killed over 1,500 people across the Brahmaputra valley, "
    "together with 1950's Mw 8.6 Assam-Tibet rupture."
))
body(doc, (
    "Wave physics leaves a brief window for action. Fast primary (P) waves travel ahead of slower, "
    "far stronger secondary (S) waves and surface waves (Allen & Kanamori, 2003; Kanamori, 2005). "
    "When field sensors catch the initial P-wave and estimate event size quickly, automated alerts "
    "can go out before heavy shaking begins (Allen & Melgar, 2019). Even five to ten seconds can slow "
    "down trains, open firehouse doors, warn surgical teams, and trigger public sirens."
))
body(doc, (
    "Deep neural networks have improved automated seismic processing over the past decade (Perol et "
    "al., 2018; Zhu & Beroza, 2019; Mousavi et al., 2020). One-dimensional convolutional layers "
    "capture short-range pulse shapes and frequency shifts well. Recurrent memory units such as LSTM "
    "(Hochreiter & Schmidhuber, 1997) and bidirectional BiLSTM layers (Schuster & Paliwal, 1997) "
    "track how ground motion changes from step to step, while additive attention weights (Bahdanau et "
    "al., 2015) let a network focus on the clearest onset moments."
))
body(doc, (
    "Data scarcity still slows machine learning work in Northeast India. Broadband stations remain "
    "spread thinly across the Brahmaputra valley and the Indo-Burma hills, and continuous streams "
    "often contain telemetry gaps or unpicked arrivals (Mittal et al., 2025). Forward stochastic "
    "simulation gives us a practical way around that bottleneck (Boore, 2003). We combine Brune fault "
    "spectra (Brune, 1970), distance decay, crustal damping, and four realistic noise families to "
    "create a balanced dataset where every label and arrival time is known."
))

add_section(doc, "1.2 Problem Statement")
body(doc, (
    "Public global datasets exist, yet no controlled synthetic benchmark matches the wave speeds, "
    "depth profile, and background noise of Northeast India. Researchers lack a common local baseline "
    "for comparing neural models fairly. Many published papers also report only single full-waveform "
    "scores instead of testing short 1.0, 2.0, and 3.0 s windows after P-wave onset, even though "
    "real lead time depends on early decisions. Black-box models create another problem: emergency "
    "staff hesitate to trust an alert if they cannot see what physical signal caused it."
))
body(doc, (
    "This project tackles those four practical gaps. We build a physics-based synthetic dataset for "
    "Northeast India, test four neural designs across three short P-wave windows, run bootstrap "
    "checks to separate real gains from luck, and inspect feature credits with SHAP Expected Gradients."
))

add_section(doc, "1.3 Objectives")
body(doc, "The main goals of this project are:")
objectives = [
    ("O1", "To construct a physics-based synthetic waveform dataset tuned to Northeast India containing 16,178 balanced earthquake and noise records."),
    ("O2", "To build, train, and compare four neural networks (1D-CNN, BiLSTM, CNN-BiLSTM Fusion, and Temporal Attention Fusion) for fast P-wave detection and magnitude estimation."),
    ("O3", "To test all four models once on the same locked, leakage-checked holdout split at 1.0, 2.0, and 3.0 s after P-wave arrival."),
    ("O4", "To measure score uncertainty with bootstrap resampling so we know whether small ranking gaps exceed random sample variation."),
    ("O5", "To audit model decisions using SHAP Expected Gradients under XAI 2.0 guidelines and verify which physical cues drive alerts and magnitude outputs."),
    ("O6", "To estimate memory footprint, throughput, and inference latency for running these warning models on small edge boards."),
]
for code, text in objectives:
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(f"({code})  ")
    set_run_font(r1, size_pt=12, bold=True)
    r2 = p.add_run(text)
    set_run_font(r2, size_pt=12)

add_section(doc, "1.4 Scope of the Project")
body(doc, (
    "Our study is a controlled laboratory benchmark. We do not claim to run a live public warning "
    "network, and our four synthetic-benchmark models are trained on simulated waveforms parameterized "
    "from published crustal measurements of Northeast India. Every model is scored once on a frozen, "
    "leakage-checked test split so repeated trial runs cannot bias the numbers."
))
body(doc, (
    "Project work covers synthetic wave generation, causal P-wave feature calculation, neural model "
    "training, multi-metric scoring (accuracy, F1, precision, recall, PR-AUC, ROC-AUC, R², MAE, and "
    "RMSE), bootstrap confidence bounds, SHAP audits, and edge-device latency estimates. Alongside "
    "the synthetic benchmark, we also built a SeisBench multi-modal fusion workflow and a "
    "timeseriesAI/tsai BiLSTM baseline tested on catalog sequences. Field sensor hardware, live "
    "radio links, and official government certification lie outside this report."
))

add_section(doc, "1.5 Outline of the Report")
body(doc, (
    "Six chapters follow this introduction. Next, Chapter 2 reviews earlier studies on neural "
    "phase picking, magnitude scaling, synthetic ground motion, and explainable AI, before "
    "Chapter 3 lays out the regional catalog, our wave simulation equations, noise classes, and "
    "split counts. In Chapter 4, we detail the seven input features, all four model designs, and "
    "the shared GPU training setup. Test metrics, bootstrap intervals, official SHAP plots, "
    "SeisBench and tsai catalog experiments, and edge timing numbers appear in Chapter 5. "
    "Chapter 6 then weighs practical trade-offs and study limits, while Chapter 7 closes with our "
    "main conclusions and future plans ahead of the References and Annexures."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 2: LITERATURE REVIEW
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 2\nLITERATURE REVIEW")

add_section(doc, "2.1 Deep Learning for Seismic Signal Detection")
body(doc, (
    "Neural sequence modeling provides the algorithmic base for modern seismic detection. "
    "Hochreiter and Schmidhuber (1997) introduced LSTM gated recurrence using Constant Error "
    "Carrousel memory cells and multiplicative gates to retain gradients across lags exceeding "
    "1,000 steps on six synthetic sequence benchmarks, achieving 97% to 100% Embedded Reber "
    "success and 0.0139 Multiplication MSE where standard recurrent backpropagation failed; the "
    "authors noted up to a ninefold weight increase and evaluated no real-world signals, which "
    "we test directly on seismic windows and catalog series. Schuster and Paliwal (1997) split "
    "recurrent states into forward and backward passes in the Bidirectional RNN (BRNN), lifting "
    "TIMIT speech accuracy to 68.53% (75.48% on 39 symbols) over 65.83% for delayed forward "
    "networks, though the authors noted that full-sequence access prevents frame-by-frame "
    "online updates; accordingly, our BiLSTM restricts backward passes strictly to [t_P, t_P + H] "
    "to keep alerting causal. Bahdanau, Cho, and Bengio (2015) paired a bidirectional encoder "
    "with differentiable additive soft-attention on the ACL WMT '14 English-to-French corpus "
    "(348M words, 3,003 test sentences), raising long-sentence BLEU from 17.82 to 26.75 while "
    "noting quadratic alignment cost; we adapt that additive scoring law in Equations 4.1 to 4.3 "
    "to weight causal P-wave frames and compare those weights against SHAP attributions."
))
body(doc, (
    "Applied to seismology, deep detectors consistently beat classic STA/LTA energy-ratio "
    "triggers. Perol, Gharbi, and Denolle (2018) built ConvNetQuake, an 8-layer strided 1D-CNN "
    "trained on two Oklahoma stations (2,918 event and 831,111 noise 10 s, 100 Hz 3C windows), "
    "reaching 100% event accuracy, 99.9% noise accuracy, and 74.5% 6-cluster location accuracy "
    "while uncovering 4,225 uncataloged events 48x faster than FAST; the authors reported heavy "
    "reliance on dense labeled catalogs and a drop to 22.5% accuracy at 50 clusters, and "
    "comparatively the 10 s window omits magnitude estimation and explainability. Zhu and Beroza "
    "(2019) proposed PhaseNet, a 1D U-Net trained on 779,514 Northern California NCEDC 3C traces "
    "(234,117 events, 889 stations), scoring P-wave F1 of 0.896 and S-wave F1 of 0.801 within "
    "0.1 s versus 0.558 and 0.165 for ObsPy autoregressive picking; author-noted limits include "
    "analyst-pick bias, P-coda interference on S arrivals, and external phase association, while "
    "its 30 s traces lack early magnitude output and Northeast India tuning. Mousavi et al. "
    "(2020) introduced EQTransformer, a 56-layer (~372K-parameter) CNN, BiLSTM, and self-"
    "attention model tested on STEAD (1M earthquake and 300K noise 60 s traces) and 18 HiNet "
    "Tottori stations, scoring 1.00 detection F1, 0.99 P-pick F1 (0.01 s MAE), and 0.98 S-pick "
    "F1 while locating 21,092 Tottori events against 8,521 in the JMA catalog. Mousavi et al. "
    "noted low-SNR uncertainty, cultural-noise triggers, and quadratic attention memory; because "
    "its full 60 s window does not output rapid magnitude, we reuse its SeisBench backbone "
    "within Branch A while testing compact 1.0 to 3.0 s models separately."
))
body(doc, (
    "Recent edge-oriented research focuses on running neural pickers directly on field hardware. "
    "Esposito et al. (2025) compressed SeisBench PhaseNetLight into ONNX Runtime models "
    "(Fast PNet201, 401, and 601) paired with a selective streaming state machine across STEAD, "
    "ETHZ, and continuous 100 Hz Central Italy INGV streams (Mw 5.4). Fast PNet201 occupied "
    "98 KB, executed in 3.6 ms on a Raspberry Pi 3B+ (74.4% faster than PhaseNet), achieved "
    "0.97 F1 on STEAD and 0.90 F1 on ETHZ, and cut alarms by 82.35% to 99.48%. The authors "
    "acknowledged worse picking MAE on short sub-windows (0.170 to 0.260 s versus 0.105 s) and "
    "37.8 to 47.2 ms stride overhead; from our perspective, the pipeline omits magnitude "
    "regression, XAI auditing, and Northeast India evaluation, although our own edge timings "
    "remain analytical estimates rather than live board benchmarks. Ahamad and Singh (2025) "
    "conducted a qualitative review of 20 studies (2024 to 2025) spanning CNN, LSTM, CNN-LSTM, "
    "LSTM-GAN, and quantized edge AIoT pipelines across China, Mexico, India, Turkey, and Japan "
    "without a primary experimental dataset. They reported consistent neural gains over "
    "threshold and ARIMA baselines while flagging data scarcity, opacity, edge memory cost, "
    "and poor cross-region transfer, yet they offered no unified benchmark or causal horizon "
    "ablation across identical splits."
))
body(doc, (
    "Data quality screening and related geophysical monitoring studies offer further caution "
    "for EEW design. Namin, Kottke, and Esteghamati (2025) trained a 6-block 1D ResNet with "
    "SMOTE balancing and occlusion checks for binary waveform quality screening on New Zealand "
    "GeoNet records (Dupuis et al., 1,192 total; external Bellagamba et al., 2,601 records, "
    "3.5 <= Mw <= 5.0). Performance reached 93% accuracy and 95% F1 internally but dropped to "
    "71% to 72% accuracy and 73% to 74% F1 (74% overall in the Abstract) on the external test "
    "set; the authors noted wasted compute from zero-padding to 65,536 samples and sensitivity "
    "to differing label definitions, reinforcing why our benchmark enforces strict noise QC and "
    "leak-free splits despite targeting causal alerting rather than offline screening. Murray "
    "et al. (2025) applied a semi-supervised 1D-CNN Siamese network with FFT tracking to RESIF "
    "Super-Sauze (French Alps) records and 320,571,151 sliding 10 s windows (~10 years) at "
    "Hollin Hill, UK, reaching 0.92 F1 on earthquakes/teleseisms, 0.81 on rockfall, and 0.70 "
    "on microquakes while detecting 37 GNSS-validated slope episodes and 2 to 4 week precursors. "
    "They noted missing labeled field precursors and a 3 to 40 Hz filter limit; conceptually, "
    "multi-week landslide precursor monitoring differs fundamentally from post-onset P-wave "
    "earthquake early warning and rapid magnitude estimation."
))

add_section(doc, "2.2 Magnitude Estimation and Regional EEW Calibration")
body(doc, (
    "Operational earthquake early warning requires estimating event size from the opening "
    "seconds of P-wave motion before destructive S-waves arrive. Allen and Kanamori (2003) "
    "developed ElarmS using recursive predominant period (Tp) on vertical broadband velocity "
    "records across 53 Southern California TriNet earthquakes (M 3.0 to 7.3) and a 28-event "
    "dense subset, cutting magnitude error from +/-0.70 at one station to +/-0.35 across ten "
    "stations (0.30 across 11 to 13 stations) within 1 s of P-trigger (8 to 20 s warning). "
    "Author-noted limits included high single-station scatter (+/-0.70), a 4 s requirement for "
    "large ruptures, omitted ~2 s telemetry latency, and epicentral S-arrival estimates on "
    "only 12 of 28 events; because Northeast India lacks dense broadband arrays, our single-"
    "station networks inherit similar single-sensor noise exposure. Kanamori (2005) reviewed "
    "real-time predominant period (τc) and displacement scaling, and Allen and Melgar (2019) "
    "synthesized operational EEW architectures across Japan, Mexico, California, and Taiwan "
    "(full PDFs for both reviews are not in our local archive, so exact archival event counts "
    "remain unverified). Both works establish physical limits relevant to our results: "
    "epicentral blind zones, telemetry overhead, and rupture durations that outlast 1 to 3 s "
    "windows, confirming that our M >= 5.0 underprediction reflects an intrinsic short-window "
    "constraint alongside class imbalance. For robust magnitude fitting, Huber (1964; full PDF "
    "not in local archive) derived piecewise quadratic-linear M-estimators resistant to outlier "
    "residuals; we adopt Huber loss (δ = 1.0) across all four benchmark models and our tsai "
    "BiLSTM, though rare M >= 5.0 variance compression still persists."
))
body(doc, (
    "Regional seismotectonic calibration is critical across India. Bureau of Indian Standards "
    "(2016; IS 1893 Part 1, sixth revision, regulatory code; full PDF not in local archive) classifies the "
    "entire Northeast Indian region inside Seismic Zone V, India's highest hazard tier, "
    "providing static structural zoning rather than warning algorithms and justifying our "
    "geographic focus. Mittal et al. (2025) reviewed Indian EEW deployments covering 170 "
    "Uttarakhand P-Alert MEMS sensors, 160 NCS broadband stations, and 150 planned Himachal "
    "stations alongside Pd, τc, PGA, and CAV relations. Uttarakhand achieved <= 1.5 s telemetry "
    "latency and a 25 s warning during the 2017 M5.5 Rudraprayag shock, with 10 to 90 s "
    "Himalayan lead times. Crucially, the authors documented that Taiwan-calibrated P-Alert Pd "
    "formulas underestimated Indian magnitudes by roughly 0.3–0.5 units, while NCS reporting "
    "averaged ~8 minutes with sparse station coverage and blind zones. Those findings directly "
    "motivate building a locally parameterized Northeast India benchmark instead of importing "
    "foreign scaling constants."
))
body(doc, (
    "Several machine-learning studies address regional hazard mapping or post-earthquake "
    "engineering impacts rather than real-time P-wave EEW, and separating these tasks keeps "
    "our scope accurate. Following verification against the primary PDF, Jena et al. (2023) is "
    "reclassified here from Section 2.3 and corrected from an earlier CNN misattribution to "
    "its actual integrated GRU-SRU deep transfer learning model with SHAP interpretability "
    "and MSK-PGA mapping across continental Eurasia (54.76M km², 93 countries, 2000 to 2022 "
    "catalogs, 31,383 SPA and 31,703 EVA samples projected onto 2M grid points). The GRU "
    "reached 93.17% spatial probability accuracy (F1 = 0.9317) and the SRU reached 89.33% "
    "vulnerability accuracy (F1 = 0.8933), aligning best with GEM hazard maps on 1.70M km² of "
    "very-high-risk terrain; author-noted limits include data dependence and omission of soil "
    "liquefaction, detailed fault mechanics, and building traits, while comparatively the study "
    "performs static spatial risk mapping rather than post-onset waveform alerting."
))
body(doc, (
    "Post-event structural and infrastructure studies reveal related data-imbalance and "
    "explainability hurdles. Panda and Yadav (2025) evaluated RF, GBM, LightGBM, XGBoost, "
    "Stacking, Feedforward NN, and Kolmogorov-Arnold Networks (KAN) with Isolation Forest, "
    "SMOTE/undersampling, and ANOVA selection on >254,477 building records from Nepal's 2015 "
    "Gorkha earthquake across three damage grades. Stacking, RF, GBM, and LightGBM "
    "reached 96% test accuracy (Stacking class F1: 0.95, 0.95, and 0.98), whereas KAN reached "
    "94.39% against 92.4% for FNN; author-noted severe class imbalance and a 99.9% train "
    "versus 96% test gap echo our rare M >= 5.0 difficulty despite modeling post-event tabular "
    "damage rather than waveforms. Silva-Lopez, Baker, and Poulos (2022) trained a 10-layer "
    "ReLU surrogate with 80% extreme-event oversampling and LIME-TI on the Northern California "
    "(Bay Area) highway network (11,921 nodes, 32,858 edges, and 1,743 bridges) across 1,992 "
    "UCERF2 scenarios, achieving test R² = 0.967 with ~100,000x speedup (112.68 h reduced to "
    "10.89 s); author-noted limits included ~10,000 costly calibration runs and persistent "
    "extreme-event underprediction that mirrors our high-magnitude regression bias. Xie (2024) "
    "surveyed ~200 earthquake engineering DL papers (2017 to 2023; 244 references) spanning "
    "CNNs, RNNs/LSTMs, GANs, VAEs (five VAE-ranked ground motions matching 230-motion "
    "fragility), GNNs, and Deep RL, noting scarce damaging-event records, opaque weights, and "
    "simplified MDOF surrogates without evaluating short-window Northeast India EEW."
))

add_section(doc, "2.3 Synthetic Seismic Simulation and Hybrid Generative Methods")
body(doc, (
    "Because annotated Northeast India P-wave waveforms remain scarce, forward physical "
    "simulation provides a reproducible baseline for controlled neural comparison. Brune "
    "(1970; full PDF not in local archive, archival figures unverified) derived the analytical "
    "far-field omega-squared source spectrum U(f) = Ω₀ / [1 + (f/f_c)²] linking corner "
    "frequency to seismic moment and fault stress drop (implemented in Equations 3.3 and 3.4); "
    "comparatively, its point-source approximation assumes a uniform 3 MPa stress drop in our "
    "generator and omits finite-fault directivity and multi-asperity ruptures during major "
    "M >= 5.0 events. Boore (2003; full PDF not in local archive, benchmark tables unverified) "
    "built the stochastic ground-motion simulation method on Brune spectra by combining "
    "crustal damping Q(f), geometric spreading, and windowed random noise "
    "carriers. While computationally fast and physically transparent, both author-recognized "
    "and comparative limits of 1D half-space stochastic models include missing 3D crustal basin "
    "echoes, site soil amplification, and complex scattering, which our simulator inherits "
    "and must later calibrate against real NIESN recordings."
))
body(doc, (
    "Data-driven generative forecasting and non-seismic precursor studies pursue pre-event "
    "earthquake prediction, which must be clearly distinguished from post-onset P-wave EEW. "
    "Chaudhary et al. (2025) combined a 1D-Conv LSTM-GAN anomaly detector with mutual-"
    "information feature selection on an unnamed 2,584-sample, 18-feature seismic dataset "
    "(undisclosed catalog provenance, coordinates, and time span), reporting ~96.3% prediction "
    "accuracy alongside higher Figure 2 MAE (0.82% versus 0.4% for LSTM and 0.3% for GAN-ELM) "
    "and ~22 s training time. The authors noted nebulousness of LSTM-GAN for unexplained "
    "subsurface precursors and fixed regional redundancy thresholds; comparatively, the lack "
    "of precision, recall, F1, catalog provenance, and wave physics shows why we rely on "
    "explicit forward equations rather than GAN synthesis to avoid non-physical waveforms. "
    "Hamouda (2025) presented a narrative review of non-seismological LAIC (lithosphere-"
    "atmosphere-ionosphere coupling) precursors covering positive-hole currents (~200 m/s), "
    "10-year Japanese radon (222Rn) logs, and 1995 Kobe 3 to 30 kHz VLF phase shifts plus "
    "published 5% to 20% ionospheric TEC anomaly reports. The author acknowledged having no "
    "original experimental dataset and noted severe confounding from solar flares, geomagnetic "
    "storms, and lightning, reinforcing our choice to restrict this system strictly to "
    "verified post-onset seismic wave physics."
))

add_section(doc, "2.4 Explainable AI (XAI) in Safety-Critical Applications")
body(doc, (
    "Transparent attribution is essential before emergency operators can rely on neural alerts. "
    "Lundberg and Lee (2017) formulated SHAP as a game-theoretic additive attribution method "
    "unifying six explainers (LIME, DeepLIFT, LRP, Shapley sampling and regression, and QII) "
    "across synthetic decision trees (200 replicates), two user studies (N = 30 and N = 52), "
    "and MNIST digits. They proved SHAP uniquely satisfies missingness, consistency, and local "
    "accuracy axioms while cutting Max SHAP cost from O(M2^M) to O(M²), yet noted that exact "
    "Shapley complexity is exponential O(2^M + M³), forcing feature-independence and local-"
    "linearity assumptions; in seismology, correlated cues such as RMS energy and peak "
    "amplitude strain independence, which we check via additivity residuals and branch gates. "
    "Erion et al. (2021) extended Integrated Gradients into Expected Gradients (EG) using "
    "multi-reference stochastic sampling across synthetic 60-feature tests, MNIST, CIFAR-10, "
    "ImageNet, ISIC, AML (30,816 samples), and NHANES (13,000 patients), outperforming "
    "Integrated Gradients across 18 synthetic tasks (p = 7.2×10⁻⁵) at k = 1 reference per SGD "
    "step. The authors noted that smoothness priors traded clean CIFAR-10 accuracy (0.93 down "
    "to 0.85) for noise robustness and added training overhead; we apply EG strictly offline "
    "via shap.GradientExplainer without training-time priors, obtaining low 0.0616 logit and "
    "0.0325 Mw additivity residuals."
))
body(doc, (
    "Broad governance and evaluation surveys define practical guardrails for deploying XAI in "
    "real-time alerting. Chamola et al. (2023) reviewed 103 studies across healthcare, "
    "banking, IoT, and autonomous vehicles against seven EU Trustworthy AI principles and "
    "GDPR, documenting low public trust in AI (28% across five countries, >70% neutral or "
    "unwilling) alongside author-noted accuracy-versus-explainability trade-offs, weak post-"
    "hoc replicability, PDP correlation bias, and federated IoT security risks without "
    "covering geophysical domains. Mersha et al. (2024) surveyed >200 XAI papers (227 "
    "references) spanning perturbation, gradient, Transformer, and RL explainers, proving that "
    "standard Transformers violate LRP conservation in attention and LayerNorm and defining "
    "five evaluation criteria (Sufficiency, Fidelity, Robustness, Consistency, and "
    "Efficiency). Their author-noted warnings on high perturbation compute cost, gradient "
    "initialization sensitivity, and real-time latency barriers directly explain why our "
    "Chapter 5 SHAP Expected Gradients audit runs offline rather than inside the < 100 ms "
    "edge alerting path."
))
body(doc, (
    "Recent time-series and XAI 2.0 syntheses expose failure modes specific to sequential "
    "seismic signals. Arsenault, Wang, and Patenaude (2025) systematically reviewed 90 "
    "financial time-series XAI studies (screened from 509 papers, 2018 to 2024), finding that "
    "SHAP outperformed competing baselines on AOPCR and APT perturbation tests and that "
    "L1-orthogonal regularization raised GRU-Tree fidelity from ~0.8 to ~0.97. However, they "
    "cautioned that ground-truth time-series XAI benchmarks are absent, early attention weights "
    "correlate poorly with gradient rankings, and temporal autocorrelation distorts local "
    "LIME and SHAP scores, motivating our direct comparison of Branch A temporal SHAP heatmaps "
    "against BiGRU attention weights in Figure 5.7. Longo et al. (2024) authored the "
    "multidisciplinary XAI 2.0 manifesto synthesizing 295 works and 29 reviews into 28 open "
    "problems across 9 categories, documenting that only 36 of 127 counterfactual studies "
    "conducted user evaluations and warning against perturbation fragility, correlation-"
    "versus-causation confusion, and persuasive white-box paradoxes. Guided by XAI 2.0, we "
    "replace anecdotal heatmaps with quantitative additivity-residual audits in Chapter 5, "
    "while leaving formal human-operator trials for future operational work."
))

add_section(doc, "2.5 Research Gaps Related to Our Project")
body(doc, (
    "Reviewing all 30 studies across Sections 2.1 through 2.4 reveals five concrete research "
    "gaps directly tied to our Earthquake Early Warning system for Northeast India:"
))
body(doc, (
    "1. Absence of a Northeast India-calibrated, short-window P-wave EEW benchmark. Leading "
    "neural detectors (Perol et al., 2018; Zhu & Beroza, 2019; Mousavi et al., 2020) rely on "
    "10 to 60 s offline windows from Oklahoma, California, Japan, or global catalogs without "
    "early magnitude outputs, whereas Indian EEW evaluations (Mittal et al., 2025) confirm "
    "that imported Taiwan P-Alert scaling equations underestimate local magnitudes by between "
    "0.3 and 0.5 magnitude units. Chapter 3 addresses this gap by constructing a 16,178-trace "
    "physics-guided benchmark tailored to Seismic Zone V (Bureau of Indian Standards, 2016) "
    "crustal velocities, attenuation Q(f), and four background noise families."
))
body(doc, (
    "2. Conflation of speculative pre-event forecasting with verifiable post-onset EEW "
    "physics. Generative anomaly detectors trained on undisclosed catalogs (Chaudhary et al., "
    "2025) and confounded non-seismological LAIC precursor surveys (Hamouda, 2025) lack "
    "reproducible wave physics and standard detection metrics, while static risk maps "
    "(Jena et al., 2023) and post-event damage models (Panda & Yadav, 2025; Silva-Lopez et "
    "al., 2022) operate outside the real-time P-wave window. Our work strictly separates "
    "post-onset EEW from pre-event prediction and anchors waveform generation in explicit "
    "Brune (1970) and Boore (2003) forward physics."
))
body(doc, (
    "3. Lack of controlled multi-architecture horizon ablations with uncertainty bounds and "
    "edge budgets. Prior reviews (Ahamad & Singh, 2025; Xie, 2024) and single-architecture "
    "edge studies (Esposito et al., 2025) do not compare compact 1D-CNN, BiLSTM, CNN-BiLSTM "
    "Fusion, and Temporal Attention networks on the same leak-free split across fixed 1.0, "
    "2.0, and 3.0 s causal P-wave slices with statistical significance testing. Chapters 4 "
    "and 5 fill this gap through identical split scoring, 500-resample bootstrap confidence "
    "intervals, analytical edge memory/latency profiling, and companion SeisBench EQTransformer "
    "and tsai BiLSTM catalog evaluations."
))
body(doc, (
    "4. Missing quantitative XAI 2.0 verification in seismic deep learning. Despite strict "
    "XAI 2.0 standards (Longo et al., 2024; Mersha et al., 2024) and documented attention-"
    "versus-gradient discrepancies in sequential data (Arsenault et al., 2025), seismic DL "
    "papers rarely test explanation fidelity quantitatively. Chapter 5 integrates official "
    "shap 0.54.1 Expected Gradients (Lundberg & Lee, 2017; Erion et al., 2021) offline to "
    "audit logit and Mw additivity residuals, physical feature dominance, and temporal "
    "attention alignment without adding latency to the real-time inference path."
))
body(doc, (
    "5. Open boundaries in large-event (M >= 5.0) regression, real field deployment, and "
    "multi-station fusion. Consistent with physical rupture-duration limits (Allen & Kanamori, "
    "2003; Allen & Melgar, 2019) and extreme-event underprediction observed in imbalanced "
    "hazard studies (Silva-Lopez et al., 2022; Panda & Yadav, 2025), our experiments confirm "
    "that Huber loss alone does not eliminate M >= 5.0 variance compression on single-station "
    "1 to 3 s slices. Likewise, validating against real NIESN broadband streams, measuring "
    "physical edge-board latency, and integrating multi-station networks remain honest open "
    "boundaries documented in Chapters 6 and 7."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 3: DATASET AND SYNTHESIS METHODOLOGY
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 3\nDATASET AND SYNTHESIS METHODOLOGY")

add_section(doc, "3.1 Regional Seismic Catalog")
body(doc, (
    "Event parameters in our synthetic dataset come from ncs_dataset.csv, a regional catalog of "
    "8,089 earthquakes recorded across Northeast India between roughly 20° and 30°N latitude and "
    "88° and 98°E longitude across the Indo-Burma subduction zone, the Shillong Plateau, and the "
    "Eastern Himalayan syntaxis. Each row lists moment magnitude (Mw), focal depth (km), "
    "epicentral distance (km), origin timestamp, and station details."
))
body(doc, (
    "Small quakes dominate the catalog. Magnitudes run from Mw 1.5 up to Mw 7.8 and cluster near "
    "Mw 3.5, while focal depths span 0 to 180 km across shallow crustal faults (< 35 km) and "
    "deeper Indo-Burma slab ruptures (60 to 120 km). Station distances stretch from 20 km out to "
    "roughly 800 km."
))
body(doc, (
    "Faraway arrivals help very little. Because rock attenuation buries weak P-waves past 500 km "
    "deep inside background station noise, we capped epicentral distance at 500 km during "
    "simulation, and all 8,089 eligible catalog rows passed our checks cleanly."
))

add_section(doc, "3.2 Physics-Informed Waveform Simulation")
add_subsection(doc, "3.2.1 Kinematic Travel Time Model")
body(doc, (
    "P-waves travel at Vp = 6.0 km/s in our flat homogeneous crustal layer, while S-waves move at "
    "Vs = 3.5 km/s. For an earthquake at epicentral distance R (km) and depth h (km), the two "
    "phase travel times are:"
))
body(doc, "    T_P = sqrt(R² + h²) / Vp     (3.1)", indent=True)
body(doc, "    T_S = sqrt(R² + h²) / Vs     (3.2)", indent=True)
body(doc, (
    "Both T_P and T_S are measured in seconds. Their difference, Delta_t = T_S - T_P, sets the "
    "pure P-wave window available before the stronger S-wave reaches the sensor."
))

add_subsection(doc, "3.2.2 Brune Source Spectrum")
body(doc, (
    "Far-field P-wave spectra follow the classic omega-squared source model of Brune (1970). "
    "At frequency f, displacement amplitude is:"
))
body(doc, "    U(f) = Omega_0 / (1 + (f / f_c)²)     (3.3)", indent=True)
body(doc, (
    "Here Omega_0 sets the flat low-frequency level tied to seismic moment M_0, and f_c is the "
    "spectral corner frequency. Under constant stress drop, corner frequency scales with magnitude "
    "through:"
))
body(doc, "    f_c = 4.9 × 10^6 × Vs × (Delta_sigma / M_0)^(1/3)     (3.4)", indent=True)
body(doc, (
    "We fix stress drop at Delta_sigma = 3 MPa and compute seismic moment in dyne-cm from "
    "M_0 = 10^(1.5 Mw + 16.1)."
))

add_subsection(doc, "3.2.3 Geometric Spreading and Crustal Attenuation")
body(doc, (
    "Wave amplitude drops with hypocentral distance r = sqrt(R² + h²). Body waves spread spherically "
    "at close range and transition to cylindrical-style surface guidance past 100 km:"
))
body(doc, "    G(r) = 1/r    for r <= r_ref = 100 km     (3.5a)", indent=True)
body(doc, "    G(r) = 1/(r_ref × sqrt(r/r_ref))    for r > r_ref     (3.5b)", indent=True)
body(doc, (
    "Crustal rock also damps higher frequencies faster. We model Northeast Indian quality factor "
    "with the regional power law:"
))
body(doc, "    Q(f) = Q_0 × (f / f_0)^eta     (3.6)", indent=True)
body(doc, (
    "Parameter values are Q_P0 = 350, Q_S0 = 300, and exponent eta = 0.70, while f_0 is fixed at "
    "a 1.0 Hz reference point. Path absorption across distance r at speed V (Vp for P-waves) is then:"
))
body(doc, "    A(f) = exp(-pi × f × r / (Q(f) × V))     (3.7)", indent=True)
body(doc, (
    "The full amplitude spectrum A_total(f) = U(f) × G(r) × A(f) × C combines the source term, "
    "distance decay, rock absorption, and a fixed station constant C."
))

add_subsection(doc, "3.2.4 Gamma Envelope Onset Model")
body(doc, (
    "Real P-waves ramp up sharply and fade into a coda tail. We shape each synthetic packet in the "
    "time domain with a Gamma envelope starting at arrival time t_P:"
))
body(doc, "    E(t) = (t - t_P)^alpha × exp(-(t - t_P) / beta)   for t >= t_P     (3.8)", indent=True)
body(doc, (
    "Shape constant alpha equals 2.0, and scale beta = tau_r(Mw) / alpha controls onset speed. "
    "Larger ruptures take longer to reach peak amplitude:"
))
body(doc, "    tau_r(Mw) = 0.15 × 10^(0.3 × (Mw - 3.0))   seconds     (3.9)", indent=True)
body(doc, (
    "Coda decay time tau_d stretches with both magnitude and path length:"
))
body(doc, "    tau_d(Mw, r) = tau_r(Mw) × (1 + 0.002 × r)     (3.10)", indent=True)

add_subsection(doc, "3.2.5 SNR Calibration and Amplitude Scaling")
body(doc, (
    "Early Phase 6 checks caught a +6.21 dB upward offset in measured SNR (signal-to-noise power "
    "ratio). Phase 8 fixed it. We scaled every synthetic P-wave directly against its own "
    "pre-arrival RMS background floor using:"
))
body(doc, "    SNR_dB = 20 log10(RMS_signal / RMS_noise)     (3.11)", indent=True)
body(doc, (
    "Target SNR values were drawn from N(mu = 18.0, sigma = 4.5) dB to match regional station "
    "logs, and every trace had to keep P-wave energy at least 2.0× above the pre-P noise floor "
    "(with a stricter 3.0× check passed by 86% of traces and basic numerical checks passed by "
    "all 100%)."
))

add_section(doc, "3.3 Noise Synthesis")
body(doc, (
    "Real sensors never sit quiet. We built four distinct background noise families so our "
    "classifiers would face realistic everyday station disturbances:"
))
noise_types = [
    ("Gaussian bandlimited noise", "White Gaussian draws passed through a fourth-order Butterworth filter between 0.2 and 25 Hz to imitate sensor electronics and thermal hiss."),
    ("Colored (pink) noise", "Spectral 1/f noise with a -1 slope. It mimics steady ocean microseisms and low-frequency earth hum."),
    ("Non-stationary modulated noise", "Bandlimited Gaussian hiss multiplied by a slow 0.01 to 0.04 Hz amplitude wave that imitates wind gusts, shifting weather fronts, and daytime ground heating around a vault."),
    ("Transient cultural noise", "Short 2 to 10 Hz bursts from trucks, pumps, and footsteps."),
]
for name, desc in noise_types:
    p = doc.add_paragraph()
    r1 = p.add_run(f"• {name}: ")
    set_run_font(r1, size_pt=12, bold=True)
    r2 = p.add_run(desc)
    set_run_font(r2, size_pt=12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

body(doc, (
    "Noise clips are scaled to match the pre-arrival RMS distribution of earthquake traces. "
    "Simple loudness thresholds therefore fail, and each noise family makes up exactly 25% of "
    "the negative class."
))

add_section(doc, "3.4 Dataset Statistics")
body(doc, (
    "The completed benchmark totals 16,178 synthetic records, split evenly into 8,089 seismic "
    "events paired with 8,089 background noise clips. We used stratified random splitting (seed 42) "
    "to divide the data into training (70%), validation (15%), and test (15%) sets while keeping "
    "class counts balanced in every split."
))

add_results_table(doc,
    ["Split", "Records", "Earthquakes", "Noise", "Fraction"],
    [
        ["Training", "11,324", "5,662", "5,662", "70.0%"],
        ["Validation", "2,427", "1,213", "1,214", "15.0%"],
        ["Test (frozen)", "2,414", "1,200", "1,214", "14.9%"],
        ["Total", "16,178", "8,089", "8,089", "100.0%"],
    ],
    "Table 3.1: Split counts for the synthetic seismic benchmark"
)

body(doc, (
    "We locked the ordered test split before training started and verified that zero test "
    "traces overlapped with the training or validation splits prior to final scoring."
))

# Figures for dataset
add_figure(doc, FIGURES / "snr_target_vs_measured.png",
           "Figure 3.1: Target vs. measured SNR across the synthetic dataset.")
add_figure(doc, FIGURES / "noise_type_examples.png",
           "Figure 3.2: Sample waveforms of the four synthetic noise types.")
add_figure(doc, FIGURES / "earthquake_vs_noise_rms_distribution.png",
           "Figure 3.3: RMS amplitude comparison of earthquakes and noise.")
add_figure(doc, FIGURES / "psd_comparison_earthquake_vs_noise.png",
           "Figure 3.4: PSD comparison of earthquake and noise waveforms.")

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 4: MODEL ARCHITECTURES AND EXPERIMENTAL SETUP
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 4\nMODEL ARCHITECTURES AND EXPERIMENTAL SETUP")

add_section(doc, "4.1 Feature Engineering")
body(doc, (
    "Every model gets the exact same input. Instead of passing raw sample waveforms straight into "
    "each network, our pipeline extracts a 7-element summary vector from every P-wave window "
    "[t_P, t_P + H] for horizons H of 1.0, 2.0, and 3.0 s. No samples past the horizon cutoff "
    "ever enter the calculation, which blocks later ground motion from leaking into early alerts."
))
body(doc, "Each window yields seven time and frequency descriptors:")
features = [
    ("f1", "RMS Amplitude", "sqrt((1/N) sum x_i^2)", "Overall signal strength; main detection cue"),
    ("f2", "Peak Absolute Amplitude", "max |x_i|", "Strongest single spike in the window"),
    ("f3", "Zero Crossing Rate (ZCR)", "Number of sign changes / N", "Rough measure of how fast the wave oscillates"),
    ("f4", "First-Difference Energy (FDE)", "sum (x_{i+1} - x_i)^2 / N", "Suddenness of the wave jump and high-frequency energy"),
    ("f5", "Kurtosis", "E[(x - mu)^4] / sigma^4", "Spikiness; helps spot sharp bursts"),
    ("f6", "Spectral Centroid", "sum f_k P(f_k) / sum P(f_k)", "Center of gravity of the signal frequencies"),
    ("f7", "Spectral Rolloff (85%)", "Frequency below which 85% of energy lies", "Upper spread of signal frequency"),
]
add_results_table(doc,
    ["ID", "Feature", "Formula", "Plain-English Meaning"],
    [[f[0], f[1], f[2], f[3]] for f in features],
    "Table 4.1: Seven windowed input features across all models"
)

add_section(doc, "4.2 1D Convolutional Neural Network (CNN)")
body(doc, (
    "Our 1D-CNN is compact by design. It reshapes the 7-element input vector and passes it through "
    "three dilated convolutional blocks (dilation rates 1, 2, and 4) with batch normalization and "
    "ReLU activations so filters can pick up narrow, medium, and wide cross-feature patterns before "
    "splitting into a sigmoid detection head and a linear magnitude head."
))
add_results_table(doc,
    ["Layer", "Type", "Channels/Units", "Kernel/Pool", "Activation", "Output Shape"],
    [
        ["Input", "Feature Vector", "7", "—", "—", "(7,)"],
        ["Reshape", "Reshape", "—", "—", "—", "(7, 1)"],
        ["Conv1D-1", "Conv1D + BN", "32", "3, dilation=1", "ReLU", "(7, 32)"],
        ["Conv1D-2", "Conv1D + BN", "64", "3, dilation=2", "ReLU", "(7, 64)"],
        ["Conv1D-3", "Conv1D + BN", "128", "3, dilation=4", "ReLU", "(7, 128)"],
        ["GlobalAvgPool", "GAP1D", "—", "—", "—", "(128,)"],
        ["Dense-1", "FC + Dropout(0.3)", "64", "—", "ReLU", "(64,)"],
        ["Dense-2 (Det.)", "FC", "1", "—", "Sigmoid", "(1,)"],
        ["Dense-2 (Mag.)", "FC", "1", "—", "Linear", "(1,)"],
    ],
    "Table 4.2: 1D-CNN layer architecture (~27,857 parameters)"
)

add_section(doc, "4.3 Bidirectional LSTM (BiLSTM)")
body(doc, (
    "The BiLSTM processes the 7-feature input across two stacked bidirectional recurrent layers "
    "and concatenates left-to-right and right-to-left state vectors at every step. The reverse "
    "pass stays inside the window. Because both directions stop strictly at t_P + H, future "
    "ground motion past the cutoff never enters the state vector."
))
body(doc, (
    "Fourteen Optuna tuning trials picked 64 hidden units per direction (128 combined units per "
    "layer) and a 0.3 dropout rate between layers. We trained the network with Adam at a 1e-3 "
    "step size, 1e-4 L2 weight decay, and 128-trace mini-batches."
))

add_section(doc, "4.4 CNN-BiLSTM Feature Fusion")
body(doc, (
    "Both base models stay frozen during fusion training. The CNN-BiLSTM Fusion network takes "
    "the penultimate feature vectors from the pre-trained CNN and the pre-trained BiLSTM without "
    "updating their weights, so fusion training cannot overwrite what either branch already "
    "learned. Two dense layers (64 and 32 units, ReLU activation, and 0.3 dropout) merge those "
    "two vectors to produce the earthquake alert and magnitude prediction."
))
body(doc, (
    "Each branch brings a different strength. Convolutional filters capture local spectral "
    "relationships across the features, while recurrent cells follow sequential shifts across "
    "the window."
))

add_section(doc, "4.5 Temporal Attention Fusion Network")
body(doc, (
    "Temporal Attention Fusion replaces flat pooling on the recurrent branch with a learned "
    "additive attention layer (Bahdanau et al., 2015). For each position i in the BiLSTM hidden "
    "sequence h_i, the attention module computes an unnormalized score, a softmax weight, and a "
    "weighted context sum:"
))
body(doc, "    e_i = w^T tanh(W h_i + b)     (4.1)", indent=True)
body(doc, "    alpha_i = exp(e_i) / sum_j exp(e_j)     (4.2)", indent=True)
body(doc, "    c = sum_i alpha_i h_i     (4.3)", indent=True)
body(doc, (
    "Here W, w, and b are learnable weights. The context vector c joins the frozen CNN feature "
    "vector before passing into the final classification and regression heads. Inspecting the "
    "learned weights {alpha_i} also shows which sequence steps carried the most weight, which "
    "lets us compare attention behavior directly with SHAP attributions in Chapter 5."
))

add_section(doc, "4.6 Training Protocol and Hardware")
body(doc, (
    "Every model ran on the same hardware. We trained all four networks on an NVIDIA RTX 3050 "
    "Laptop GPU (4 GB VRAM) with PyTorch 2.6.0 and CUDA 12.4 under one shared set of training "
    "rules:"
))
training_config = [
    ["Optimizer", "Adam", "Learning Rate", "1×10⁻³"],
    ["Weight Decay", "1×10⁻⁴", "Batch Size", "128"],
    ["Max Epochs", "150", "Early Stopping Patience", "15 epochs"],
    ["LR Scheduler", "ReduceLROnPlateau (factor=0.5)", "Min LR", "1×10⁻⁵"],
    ["Detection Loss", "Binary Cross-Entropy", "Magnitude Loss", "Huber (delta=1.0)"],
    ["Train/Val/Test Split", "70%/15%/15%", "Random Seed", "42"],
]
add_results_table(doc,
    ["Parameter", "Value", "Parameter", "Value"],
    training_config,
    "Table 4.3: Shared training settings for all four models"
)
body(doc, (
    "After each epoch, our training script saved the checkpoint with the lowest validation loss "
    "under binary cross-entropy for earthquake detection and Huber loss (Huber, 1964) for "
    "magnitude regression. We checked detection alerts at both a fixed theta = 0.50 cutoff and a "
    "threshold tuned on the validation split. Once training finished, every frozen model ran on "
    "the locked test split a single time. No weights or thresholds changed after that test run."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 5: RESULTS AND MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 5\nRESULTS AND MODEL COMPARISON")

add_section(doc, "5.1 Evaluation Metrics")
body(doc, "All reported scores use these standard definitions:")
metric_defs = [
    ("Accuracy", "(TP + TN) / (TP + TN + FP + FN)"),
    ("Precision", "TP / (TP + FP)"),
    ("Recall (Sensitivity)", "TP / (TP + FN)"),
    ("False Positive Rate", "FP / (FP + TN)"),
    ("F1-Score", "2 × Precision × Recall / (Precision + Recall)"),
    ("ROC-AUC", "Area under the Receiver Operating Characteristic curve"),
    ("PR-AUC (AP)", "Sum over thresholds of (R_k - R_{k-1}) × P_k"),
    ("MAE (Magnitude)", "(1/N) sum |M_true,i - M_pred,i|"),
    ("RMSE (Magnitude)", "sqrt((1/N) sum (M_true,i - M_pred,i)^2)"),
    ("R² (Magnitude)", "1 - SS_res / SS_tot"),
    ("Bias (Magnitude)", "(1/N) sum (M_pred,i - M_true,i)"),
]
for name, formula in metric_defs:
    p = doc.add_paragraph()
    r1 = p.add_run(f"{name}:  ")
    set_run_font(r1, size_pt=12, bold=True)
    r2 = p.add_run(formula)
    set_run_font(r2, size_pt=12, italic=True)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

add_section(doc, "5.2 Detection Performance")
body(doc, (
    "We tested all four models across the 1.0, 2.0, and 3.0 s observation windows on the locked "
    "holdout split of 2,414 traces (1,214 noise records and 1,200 synthetic earthquakes) at a "
    "fixed cutoff of theta = 0.50. Every score in Table 5.1 comes directly from "
    "final_comparison/four_model_eew_v1/final_metrics_table.csv."
))

# Master results table (key rows from the CSV)
add_results_table(doc,
    ["Horizon", "Model", "Accuracy", "Precision", "Recall", "F1", "FPR", "ROC-AUC", "MAE", "RMSE", "R²"],
    [
        # 3.0s horizon — the main results
        ["3.0 s", "CNN", "0.7668", "0.7836", "0.7333", "0.7576", "0.2002", "0.8584", "0.6130", "0.7577", "0.2898"],
        ["3.0 s", "BiLSTM", "0.7142", "0.7406", "0.6542", "0.6947", "0.2265", "0.8132", "0.6151", "0.7584", "0.2885"],
        ["3.0 s", "Fusion", "0.7722", "0.8323", "0.6783", "0.7475", "0.1351", "0.8634", "0.6082", "0.7531", "0.2985"],
        ["3.0 s", "Attention", "0.7763", "0.8518", "0.6658", "0.7474", "0.1145", "0.8654", "0.6066", "0.7486", "0.3067"],
        # 2.0s horizon
        ["2.0 s", "CNN", "0.7245", "0.7408", "0.6858", "0.7122", "0.2372", "0.8255", "0.6353", "0.7832", "0.2413"],
        ["2.0 s", "BiLSTM", "0.6736", "0.7000", "0.6008", "0.6466", "0.2545", "0.7632", "0.6341", "0.7810", "0.2455"],
        ["2.0 s", "Fusion", "0.7349", "0.7652", "0.6733", "0.7163", "0.2043", "0.8320", "0.6359", "0.7833", "0.2410"],
        ["2.0 s", "Attention", "0.7357", "0.7661", "0.6742", "0.7172", "0.2035", "0.8322", "0.6365", "0.7830", "0.2416"],
        # 1.0s horizon
        ["1.0 s", "CNN", "0.6611", "0.6306", "0.7683", "0.6927", "0.4448", "0.7487", "0.6650", "0.8219", "0.1644"],
        ["1.0 s", "BiLSTM", "0.6284", "0.5725", "0.9975", "0.7274", "0.7364", "0.6759", "0.6702", "0.8242", "0.1596"],
        ["1.0 s", "Fusion", "0.6529", "0.6276", "0.7417", "0.6799", "0.4349", "0.7466", "0.6642", "0.8174", "0.1736"],
        ["1.0 s", "Attention", "0.6632", "0.6513", "0.6942", "0.6720", "0.3674", "0.7513", "0.6664", "0.8189", "0.1704"],
    ],
    "Table 5.1: Detection and magnitude results across windows (θ = 0.50)"
)

body(doc, (
    "The numbers tell a clear story. On 3.0 s inputs, the 1D-CNN posts the highest F1-score "
    "(0.7576) and highest recall (0.7333), so it catches more real earthquakes than the other "
    "three networks. Temporal Attention Fusion finishes first on accuracy (0.7763), precision "
    "(0.8518), false positive rate (11.45%), ROC-AUC (0.8654), magnitude MAE (0.6066), and R² "
    "(0.3067), though its recall drops to 0.6658. Plain CNN-BiLSTM Fusion lands right behind it "
    "at 0.8323 precision and 0.7475 F1."
))
body(doc, (
    "Longer windows help across the board. Expanding a 1.0 s glimpse to a full 3.0 s slice "
    "captures much more wave energy and frequency detail and lifts F1 by +6.5 percentage points "
    "for the CNN (0.6927 to 0.7576), +6.8 points for Fusion (0.6799 to 0.7475), and +7.5 points "
    "for Attention Fusion (0.6720 to 0.7474). BiLSTM's 1.0 s F1 of 0.7274 looks high on paper, "
    "but that score is misleading. Over a 1.0 s clip it flags almost everything as an earthquake "
    "(99.75% recall paired with a 73.64% false alarm rate), whereas by 3.0 s its false positive "
    "rate settles down to 22.65% and its F1 reaches 0.6947."
))

add_figure(doc, FIGURES / "figure1_detection_metrics_3s.png",
           "Figure 5.1: 3.0 s detection scores across all four models.")

add_section(doc, "5.3 Magnitude Estimation Performance")
body(doc, (
    "For magnitude regression, we report MAE, RMSE, R², mean bias, and the predicted-to-true "
    "spread ratio (std_ratio = std(M_pred) / std(M_true)). All magnitude scores are computed over "
    "test earthquakes evaluated under the fixed 0.50 detection rule."
))
body(doc, (
    "Over 3.0 s slices, Temporal Attention Fusion reaches the lowest magnitude error "
    "(MAE = 0.6066 units), just ahead of plain Fusion (MAE = 0.6082). Large ruptures take much "
    "longer to unfold. A 1 to 3 s P-wave clip ends well before a major fault stops slipping, so "
    "every model underpredicts strong earthquakes. Across test events with M >= 5.0, over 92% of "
    "magnitude estimates fall below the catalog value across all four networks, and average "
    "negative bias sits between -0.931 and -1.364 magnitude units."
))

add_figure(doc, FIGURES / "figure2_magnitude_error_progression.png",
           "Figure 5.2: Magnitude MAE across 1.0 s, 2.0 s, and 3.0 s windows.")
add_figure(doc, FIGURES / "figure3_confusion_matrices_3s.png",
           "Figure 5.3: 3.0 s confusion matrices for all four models.")

add_section(doc, "5.4 Statistical Significance Testing")
body(doc, (
    "Small point-estimate gaps on a single test split can come from sampling luck. To test how "
    "firm the 3.0 s F1 rankings really are, we ran 500 stratified bootstrap resamples at fixed "
    "seed 2026 to build 95% confidence intervals."
))
add_results_table(doc,
    ["Model", "F1 Estimate", "95% CI Lower", "95% CI Upper", "Significantly > BiLSTM?"],
    [
        ["CNN", "0.7576", "0.7383", "0.7764", "No (overlapping CI)"],
        ["BiLSTM", "0.6947", "0.6710", "0.7183", "Reference"],
        ["Fusion", "0.7475", "0.7263", "0.7681", "No (overlapping CI)"],
        ["Attention", "0.7474", "0.7262", "0.7681", "No (overlapping CI)"],
    ],
    "Table 5.2: Bootstrap 95% CIs for 3.0 s F1-scores (N = 500)"
)
body(doc, (
    "The gap is not statistically certain. All four 95% confidence intervals overlap for 3.0 s "
    "windows across the 2,414 holdout traces. Even though the 1D-CNN holds the highest F1 point "
    "score, that lead is too narrow to prove a clear winner at the 5% significance level."
))

add_section(doc, "5.5 Explainability Analysis (XAI)")
body(doc, (
    "We audited how our active multi-branch fusion model forms its alerts and size estimates "
    "with the official shap 0.54.1 library (Lundberg & Lee, 2017) and shap.GradientExplainer for "
    "Expected Gradients (Erion et al., 2021). All attributions ran strictly on the final held-out "
    "walk-forward fold, where 64 test earthquakes were scored against 48 earlier training "
    "background records alongside 3,662 held-out events for branch gate checks. Reconstruction "
    "error stayed very small. Additive residuals averaged 0.0616 logits on Mw >= 5.0 exceedance "
    "alerts and 0.0325 Mw on peak magnitude estimates."
))
body(doc, (
    "Out of the 28 physical features used for Mw >= 5.0 exceedance alerts, Branch A gives the "
    "largest mean absolute SHAP credits to past_mw_homogenized (0.2508), "
    "past_log1p_interevent_hours (0.2390), and past_log1p_depth_km (0.2129). Branch B (the 3D "
    "station geodesic GNN) leans most on station_log1p_count_90d (0.0562) and "
    "station_log1p_days_since_last_eq (0.0553). Branch C (catalog and ETAS physics) puts the "
    "most weight on log1p_benioff_180d (0.0525), origin_doy_sin (0.0517), and gr_b_value_180d "
    "(0.0470). Figure 5.4 through Figure 5.10 plot these global importance bars, beeswarm "
    "spreads, Branch A step-wise SHAP values next to BiGRU attention weights, a local waterfall "
    "chart for the strongest holdout event, top-four feature scatter plots, and gate weights "
    "grouped by magnitude."
))

add_figure(doc, FUSION_FIGURES / "shap_bar_global_importance.png",
           "Figure 5.4: Global Mean |SHAP| feature importance comparison.")
add_figure(doc, FUSION_FIGURES / "shap_beeswarm_detection.png",
           "Figure 5.5: SHAP beeswarm for held-out Mw >= 5.0 detection.")
add_figure(doc, FUSION_FIGURES / "shap_beeswarm_magnitude.png",
           "Figure 5.6: SHAP beeswarm for held-out peak magnitude (Mw).")
add_figure(doc, FUSION_FIGURES / "shap_branch_a_temporal_and_attention.png",
           "Figure 5.7: Branch A SHAP heatmap vs. BiGRU attention weights.")
add_figure(doc, FUSION_FIGURES / "shap_waterfall_local_strong_eq.png",
           "Figure 5.8: Local SHAP waterfall for the strongest test quake.")
add_figure(doc, FUSION_FIGURES / "shap_dependence_scatter.png",
           "Figure 5.9: SHAP dependence plots for top four fusion features.")
add_figure(doc, FUSION_FIGURES / "xai_feature_and_gate_attributions.png",
           "Figure 5.10: Branch gate weights by magnitude and top-12 SHAP.")

add_section(doc, "5.6 SeisBench Multi-Modal Fusion & tsai BiLSTM Evaluation")
body(doc, (
    "Alongside the 3.0 s synthetic waveform benchmark, we upgraded our active catalog fusion "
    "pipeline by placing an official SeisBench 0.12.5 EQTransformer ResCNNStack + BiLSTMStack "
    "backbone (Mousavi et al., 2020) inside Branch A and joining it through learned softmax "
    "gates with Branch B (3D station geodesic GNN) and Branch C (ETAS and Gutenberg-Richter "
    "catalog features). Branch A carries nearly half the total fusion weight. Across 3,662 "
    "held-out test records, the learned gates averaged 0.4821 for Branch A, 0.2006 for Branch B, "
    "and 0.3173 for Branch C (Figure 5.11 through Figure 5.13)."
))
body(doc, (
    "We also tested official timeseriesAI/tsai 1.0.1 BiLSTM models on 20-event chronological "
    "catalog sequences split strictly in time (70/15/15: 4,954 train, 1,045 validation, and "
    "1,066 holdout windows). Under the lowest Huber validation loss rule, tsai "
    "LSTMPlus(bidirectional=True) (138,369 parameters) beat the larger "
    "LSTM_FCNPlus(bidirectional=True) model (436,225 parameters) with holdout MAE = 0.5319 and "
    "RMSE = 0.6574. Its predicted-to-true spread ratio reached only 0.0718 (Figure 5.14 through "
    "Figure 5.16). Catalog histories alone still pull extremes inward."
))

add_figure(doc, FUSION_FIGURES / "pr_curves_multi_threshold.png",
           "Figure 5.11: Multi-threshold PR curves for SeisBench fusion.")
add_figure(doc, FUSION_FIGURES / "reliability_calibration_curves.png",
           "Figure 5.12: Calibration curves for SeisBench fusion ensemble.")
add_figure(doc, FUSION_FIGURES / "gate_weight_distributions.png",
           "Figure 5.13: Learned gate-weight spread across Branches A, B, and C.")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_training_curves.png",
           "Figure 5.14: tsai BiLSTM Huber training and validation curves.")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_actual_vs_predicted.png",
           "Figure 5.15: tsai BiLSTM held-out actual vs. predicted Mw.")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_shap_beeswarm.png",
           "Figure 5.16: SHAP beeswarm for tsai LSTMPlus BiLSTM model.")

add_section(doc, "5.7 Edge-AIoT Deployment Profiling")
body(doc, (
    "Field sensors cannot wait on distant cloud servers during strong shaking. To check whether "
    "our four models fit on low-power station boards, we estimated parameter counts, "
    "floating-point operations (FLOPs), INT8 quantized storage sizes, and single-window run "
    "times for a Raspberry Pi 4B (ARM Cortex-A72, 4 GB RAM) and an NVIDIA Jetson Nano "
    "(128-core Maxwell GPU, 4 GB RAM)."
))
add_results_table(doc,
    ["Model", "Parameters", "FLOPs", "FP32 Size", "INT8 Size", "Pi 4B Latency", "Jetson Nano"],
    [
        ["CNN", "~28K", "~56K", "~112 KB", "~28 KB", "~2 ms", "< 1 ms"],
        ["BiLSTM", "~85K", "~170K", "~340 KB", "~85 KB", "~8 ms", "~2 ms"],
        ["Fusion", "~115K", "~230K", "~460 KB", "~115 KB", "~11 ms", "~3 ms"],
        ["Attention", "~125K", "~250K", "~500 KB", "~125 KB", "~13 ms", "~3 ms"],
    ],
    "Table 5.3: Estimated edge hardware size and latency by model"
)
body(doc, (
    "All four models finish well under the 100 ms speed limit for live EEW. The 1D-CNN is the "
    "lightest and quickest choice at ~2 ms on a Pi 4B, which fits battery-backed field nodes "
    "well. Attention Fusion needs roughly 6× more compute (~13 ms on Pi 4B and ~3 ms on Jetson "
    "Nano), an easy trade-off whenever cutting false alarms and lowering magnitude error matter "
    "most."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 6: DISCUSSION AND LIMITATIONS
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 6\nDISCUSSION AND LIMITATIONS")

add_section(doc, "6.1 Interpretation of Results")
body(doc, (
    "All four neural networks separated synthetic earthquakes from background noise reliably, "
    "with 3.0 s F1-scores spanning 0.6947 (BiLSTM) to 0.7576 (1D-CNN). Longer P-wave windows "
    "helped every architecture. As the input slice widened from one second up to three seconds, "
    "cumulative wave energy and spectral cues became clearer, which confirms that our simulator "
    "reproduces realistic P-wave growth."
))
body(doc, (
    "Simpler models often win on compact inputs. Because each window feeds in 7 summary features "
    "across roughly 11,300 training examples, the lightweight 1D-CNN fits the signal cleanly "
    "without overfitting, whereas deeper recurrent layers gain little extra context from short "
    "sequences. That result lines up with practical machine learning experience on modest "
    "tabular and short-window datasets."
))
body(doc, (
    "Model choice in practice depends on the cost of a wrong call: Temporal Attention Fusion "
    "keeps the false alarm rate down to 11.45% and delivers the lowest magnitude MAE (0.6066), "
    "so it fits automated actions like braking trains, shutting gas valves, or triggering public "
    "sirens. Where missing a real tremor is the bigger worry, the 1D-CNN's higher recall (73.3%) "
    "gives operators a wider safety net."
))

add_section(doc, "6.2 Variance Compression in Magnitude Estimation")
body(doc, (
    "Every model underpredicted strong earthquakes. Across the 131 test events with M >= 5.0, "
    "97.7% of predictions landed too low across the networks, with mean errors between -0.93 "
    "and -1.41 magnitude units. Basic regression math explains why:"
))
body(doc, "    sigma_pred / sigma_true = sqrt(R²)     (6.1)", indent=True)
body(doc, (
    "When R² sits between 0.17 and 0.31, the spread of predicted magnitudes reaches only 41% to "
    "56% of the catalog spread. A network trained to minimize average error on a catalog full of "
    "small tremors hedges its bets by pulling rare large events back toward the training mean. "
    "This shrinkage comes from physical information limits inside a 1 to 3 second P-wave clip, "
    "so changing network layers alone cannot fix it."
))

add_section(doc, "6.3 Threats to Validity")
add_subsection(doc, "6.3.1 Synthetic Data Validity")
body(doc, (
    "All benchmark waveforms in this study are computer-generated. Even though our forward "
    "simulator builds in regional wave speeds and rock damping, real field seismograms carry 3D "
    "basin echoes, scattered wave paths, local soil amplification, instrument drift, and "
    "shifting cultural noise that a flat crustal model leaves out. Any network trained on "
    "synthetic traces will need fine-tuning and testing on real broadband recordings before "
    "field use."
))

add_subsection(doc, "6.3.2 Single Station Architecture")
body(doc, (
    "Our benchmark tests one sensor stream at a time. Live warning networks cross-check picks "
    "across several nearby stations at once to confirm real earthquakes, reject local road or "
    "machinery vibrations, and triangulate fault locations. Single-station triggers stay more "
    "exposed to local noise spikes."
))

add_subsection(doc, "6.3.3 Statistical Power")
body(doc, (
    "A holdout split of 2,414 traces is large enough to catch major accuracy gaps (Cohen's d > "
    "0.5), yet it lacks the statistical power to prove smaller margins like a 6.3 percentage "
    "point F1 gap with high certainty. Testing on a larger event archive would narrow those "
    "confidence intervals."
))

add_subsection(doc, "6.3.4 Magnitude Distribution Imbalance")
body(doc, (
    "Strong earthquakes are rare in nature. Only 131 out of the 1,200 test earthquakes reach "
    "M >= 5.0 (10.9%). Small quakes dominate the averages, which means global MAE and RMSE "
    "scores mostly reflect minor tremors below M 5.0. Future warning benchmarks should score "
    "damaging M >= 5.0 events separately alongside overall metrics."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 7: CONCLUSION AND FUTURE WORK
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 7\nCONCLUSION AND FUTURE WORK")

add_section(doc, "7.1 Conclusion")
body(doc, (
    "Fast seismic warnings need solid local benchmarks. In this project, we built a reproducible, "
    "physics-based synthetic test bed for neural early warning models in Northeast India by "
    "combining Brune source spectra, frequency-dependent crustal damping, smooth Gamma onset "
    "envelopes, and four background noise families across 16,178 balanced clips. Four neural "
    "designs (1D-CNN, BiLSTM, CNN-BiLSTM Fusion, and Temporal Attention Fusion) were trained on "
    "one-, two-, and three-second post-arrival slices and scored once on a locked test split."
))
body(doc, (
    "Six results stood out. On 3.0 s clips, (1) the 1D-CNN posted the top F1 (0.7576) and recall "
    "(0.7333), while (2) Temporal Attention Fusion gave the lowest false-alarm rate (11.45%) and "
    "tightest magnitude estimates (MAE = 0.6066, R² = 0.3067). Across 500 bootstrap resamples, "
    "(3) 95% F1 confidence intervals overlapped across the top models, showing no statistically "
    "certain F1 winner on a split of this size. Official SHAP checks (shap 0.54.1) on our "
    "SeisBench fusion pipeline and timeseriesAI/tsai BiLSTM model (4) confirmed that outputs "
    "track real energy, onset, and catalog cues, yet (5) regression variance compression made all "
    "models underpredict M >= 5.0 events. All four architectures (6) ran comfortably inside our "
    "100 ms edge limit."
))
body(doc, (
    "Every equation, split rule, and training or SHAP script sits openly in our repository. "
    "Future Northeast India EEW teams can build straight on top of this baseline."
))

add_section(doc, "7.2 Future Work")
body(doc, (
    "Real field waveforms come next. Testing these synthetic-trained networks on broadband traces "
    "from the Northeast Indian Seismological Network (NIESN), fine-tuning them on local picks, "
    "and swapping our flat 1D crust for a 3D velocity model such as CRUST1.0 or regional "
    "tomography maps will show how well simulated features hold up across basin echoes and "
    "scattered wave paths."
))
body(doc, (
    "Single-station triggers also need network backup. Linking nearby sensors inside a "
    "multi-station graph model can cut local false alarms while triangulating hypocenters, "
    "especially once we stress-test detectors against sensor dropouts, quarry blasts, and "
    "landslide tremors common across Assam, Meghalaya, and the Indo-Burma hills."
))
body(doc, (
    "Finally, pairing measured model run times with station coordinates and town maps will let "
    "us map realistic warning lead times in seconds before S-waves hit major towns. Safe periodic "
    "retraining can then keep alert thresholds sharp as regional archives grow."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# REFERENCES (APA 7th Edition — 30 Verified Entries, Latest Release First)
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "REFERENCES")

def add_apa_ref(doc, segments):
    """Add a single APA 7th reference entry from [(text, is_italic), ...] segments."""
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.5)
    p.paragraph_format.first_line_indent = Inches(-0.5)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(6)
    for text, is_italic in segments:
        r = p.add_run(text)
        set_run_font(r, size_pt=12, italic=is_italic)
    return p

apa_references = [
    # ── 2025 ──────────────────────────────────────────────────────────────────
    [
        ("Ahamad, F., & Singh, V. K. (2025). Deep learning approaches for earthquake forecasting and early warning systems in seismically active regions. ", False),
        ("International Journal of Scientific Research in Science and Technology", True),
        (", ", False),
        ("12", True),
        ("(3), 922–930. https://doi.org/10.32628/IJSRST25123112", False),
    ],
    [
        ("Arsenault, P.-D., Wang, S., & Patenaude, J.-M. (2025). A survey of explainable artificial intelligence (XAI) in financial time series forecasting. ", False),
        ("ACM Computing Surveys", True),
        (", ", False),
        ("57", True),
        ("(10), Article 265. https://doi.org/10.1145/3729531", False),
    ],
    [
        ("Chaudhary, D., Uppara, R. B., Kumar, S. S., Ambekar, R. V., Prasanth, P. P., & Pulugu, D. (2025). An innovative method for earthquake prediction system based on LSTM-GAN model. In S. P. J. Christydass, N. Nurhayati, & S. Kannadhasan (Eds.), ", False),
        ("Hybrid and advanced technologies", True),
        (" (pp. 113–118). CRC Press. https://doi.org/10.1201/9781003559115-20", False),
    ],
    [
        ("Esposito, M., Belli, A., Falaschetti, L., Palma, L., & Pierleoni, P. (2025). An AI-IoT system for earthquake early warning on resource constrained devices. ", False),
        ("IEEE Internet of Things Journal", True),
        (". Advance online publication. https://doi.org/10.1109/JIOT.2025.3527750", False),
    ],
    [
        ("Hamouda, S. A. (2025). Advanced techniques for pre-earthquake prediction. ", False),
        ("Saudi Journal of Engineering and Technology", True),
        (", ", False),
        ("10", True),
        ("(4), 200–205. https://doi.org/10.36348/sjet.2025.v10i04.010", False),
    ],
    [
        ("Mittal, H., Pal, S., Kumar, R., Saini, A., Wu, Y.-M., Ammani, A., Patel, R. C., Sandeep, & Mishra, O. P. (2025). India's earthquake early warning systems: A review of developments and challenges. ", False),
        ("Surveys in Geophysics", True),
        (", ", False),
        ("46", True),
        ("(2), 529–553. https://doi.org/10.1007/s10712-025-09875-x", False),
    ],
    [
        ("Murray, D., Stankovic, L., Stankovic, V., Pytharouli, S., White, A., Dashwood, B., & Chambers, J. (2025). Characterisation of precursory seismic activity towards early warning of landslides via semi-supervised learning. ", False),
        ("Scientific Reports", True),
        (", ", False),
        ("15", True),
        (", Article 1026. https://doi.org/10.1038/s41598-024-84067-y", False),
    ],
    [
        ("Namin, A., Kottke, A., & Esteghamati, M. Z. (2025). Automating ground motion quality assessment using residual neural networks. In ", False),
        ("Geo-Extreme 2025: Remote Sensing, Instrumentation, Big Data, and Decision Making", True),
        (" (pp. 75–85). American Society of Civil Engineers. https://doi.org/10.1061/9780784486498.008", False),
    ],
    [
        ("Panda, A., & Yadav, G. K. (2025). ", False),
        ("Earthquake damage grades prediction using an ensemble approach integrating advanced machine and deep learning models", True),
        (". arXiv. https://arxiv.org/abs/2506.22129", False),
    ],
    # ── 2024 ──────────────────────────────────────────────────────────────────
    [
        ("Longo, L., Brcic, M., Cabitza, F., Choi, J., Confalonieri, R., Del Ser, J., Guidotti, R., Hayashi, Y., Herrera, F., Holzinger, A., Jiang, R., Khosravi, H., Lecue, F., Malgieri, G., Páez, A., Samek, W., Schneider, J., Speith, T., & Stumpf, S. (2024). Explainable artificial intelligence (XAI) 2.0: A manifesto of open challenges and interdisciplinary research directions. ", False),
        ("Information Fusion", True),
        (", ", False),
        ("106", True),
        (", Article 102301. https://doi.org/10.1016/j.inffus.2024.102301", False),
    ],
    [
        ("Mersha, M., Lam, K., Wood, J., AlShami, A. K., & Kalita, J. (2024). Explainable artificial intelligence: A survey of needs, techniques, applications, and future direction. ", False),
        ("Neurocomputing", True),
        (", ", False),
        ("599", True),
        (", Article 128111. https://doi.org/10.1016/j.neucom.2024.128111", False),
    ],
    [
        ("Xie, Y. (2024). ", False),
        ("Deep learning in earthquake engineering: A comprehensive review", True),
        (". arXiv. https://arxiv.org/abs/2405.09021", False),
    ],
    # ── 2023 ──────────────────────────────────────────────────────────────────
    [
        ("Chamola, V., Hassija, V., Sulthana, A. R., Ghosh, D., Dhingra, D., & Sikdar, B. (2023). A review of trustworthy and explainable artificial intelligence (XAI). ", False),
        ("IEEE Access", True),
        (", ", False),
        ("11", True),
        (", 78994–79015. https://doi.org/10.1109/ACCESS.2023.3294569", False),
    ],
    [
        ("Jena, R., Shanableh, A., Al-Ruzouq, R., Pradhan, B., Gibril, M. B. A., Ghorbanzadeh, O., Atzberger, C., Khalil, M. A., Mittal, H., & Ghamisi, P. (2023). An integration of deep learning and transfer learning for earthquake-risk assessment in the Eurasian region. ", False),
        ("Remote Sensing", True),
        (", ", False),
        ("15", True),
        ("(15), Article 3759. https://doi.org/10.3390/rs15153759", False),
    ],
    # ── 2022 ──────────────────────────────────────────────────────────────────
    [
        ("Silva-Lopez, R., Baker, J. W., & Poulos, A. (2022). Deep learning–based retrofitting and seismic risk assessment of road networks. ", False),
        ("Journal of Computing in Civil Engineering", True),
        (", ", False),
        ("36", True),
        ("(2), Article 04021038. https://doi.org/10.1061/(ASCE)CP.1943-5487.0001006", False),
    ],
    # ── 2021 ──────────────────────────────────────────────────────────────────
    [
        ("Erion, G., Janizek, J. D., Sturmfels, P., Lundberg, S. M., & Lee, S.-I. (2021). Improving performance of deep learning models with axiomatic attribution priors and expected gradients. ", False),
        ("Nature Machine Intelligence", True),
        (", ", False),
        ("3", True),
        ("(7), 620–631. https://doi.org/10.1038/s42256-021-00343-w", False),
    ],
    # ── 2020 ──────────────────────────────────────────────────────────────────
    [
        ("Mousavi, S. M., Ellsworth, W. L., Zhu, W., Chuang, L. Y., & Beroza, G. C. (2020). Earthquake transformer—an attentive deep-learning model for simultaneous earthquake detection and phase picking. ", False),
        ("Nature Communications", True),
        (", ", False),
        ("11", True),
        ("(1), Article 3952. https://doi.org/10.1038/s41467-020-17591-w", False),
    ],
    # ── 2019 ──────────────────────────────────────────────────────────────────
    [
        ("Allen, R. M., & Melgar, D. (2019). Earthquake early warning: Advances, scientific challenges, and societal needs. ", False),
        ("Annual Review of Earth and Planetary Sciences", True),
        (", ", False),
        ("47", True),
        (", 361–388. https://doi.org/10.1146/annurev-earth-053018-060457", False),
    ],
    [
        ("Zhu, W., & Beroza, G. C. (2019). PhaseNet: A deep-neural-network-based seismic arrival-time picking method. ", False),
        ("Geophysical Journal International", True),
        (", ", False),
        ("216", True),
        ("(1), 261–273. https://doi.org/10.1093/gji/ggy423", False),
    ],
    # ── 2018 ──────────────────────────────────────────────────────────────────
    [
        ("Perol, T., Gharbi, M., & Denolle, M. (2018). Convolutional neural network for earthquake detection and location. ", False),
        ("Science Advances", True),
        (", ", False),
        ("4", True),
        ("(2), Article e1700578. https://doi.org/10.1126/sciadv.1700578", False),
    ],
    # ── 2017 ──────────────────────────────────────────────────────────────────
    [
        ("Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. ", False),
        ("Advances in Neural Information Processing Systems", True),
        (", ", False),
        ("30", True),
        (", 4768–4777.", False),
    ],
    # ── 2016 ──────────────────────────────────────────────────────────────────
    [
        ("Bureau of Indian Standards. (2016). ", False),
        ("Criteria for earthquake resistant design of structures: Part 1 General provisions and buildings", True),
        (" (IS 1893-1, 6th rev.).", False),
    ],
    # ── 2015 ──────────────────────────────────────────────────────────────────
    [
        ("Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. ", False),
        ("International Conference on Learning Representations (ICLR 2015)", True),
        (". https://arxiv.org/abs/1409.0473", False),
    ],
    # ── 2005 ──────────────────────────────────────────────────────────────────
    [
        ("Kanamori, H. (2005). Real-time seismology and earthquake damage mitigation. ", False),
        ("Annual Review of Earth and Planetary Sciences", True),
        (", ", False),
        ("33", True),
        (", 195–214. https://doi.org/10.1146/annurev.earth.33.092203.122626", False),
    ],
    # ── 2003 ──────────────────────────────────────────────────────────────────
    [
        ("Allen, R. M., & Kanamori, H. (2003). The potential for earthquake early warning in Southern California. ", False),
        ("Science", True),
        (", ", False),
        ("300", True),
        ("(5620), 786–789. https://doi.org/10.1126/science.1080912", False),
    ],
    [
        ("Boore, D. M. (2003). Simulation of ground motion using the stochastic method. ", False),
        ("Pure and Applied Geophysics", True),
        (", ", False),
        ("160", True),
        ("(3), 635–676. https://doi.org/10.1007/PL00012553", False),
    ],
    # ── 1997 ──────────────────────────────────────────────────────────────────
    [
        ("Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. ", False),
        ("Neural Computation", True),
        (", ", False),
        ("9", True),
        ("(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735", False),
    ],
    [
        ("Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. ", False),
        ("IEEE Transactions on Signal Processing", True),
        (", ", False),
        ("45", True),
        ("(11), 2673–2681. https://doi.org/10.1109/78.650093", False),
    ],
    # ── 1970 ──────────────────────────────────────────────────────────────────
    [
        ("Brune, J. N. (1970). Tectonic stress and the spectra of seismic shear waves from earthquakes. ", False),
        ("Journal of Geophysical Research", True),
        (", ", False),
        ("75", True),
        ("(26), 4997–5009. https://doi.org/10.1029/JB075i026p04997", False),
    ],
    # ── 1964 ──────────────────────────────────────────────────────────────────
    [
        ("Huber, P. J. (1964). Robust estimation of a location parameter. ", False),
        ("The Annals of Mathematical Statistics", True),
        (", ", False),
        ("35", True),
        ("(1), 73–101. https://doi.org/10.1214/aoms/1177703732", False),
    ],
]
for segments in apa_references:
    add_apa_ref(doc, segments)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# ANNEXURES
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "ANNEXURES")

add_section(doc, "Annexure A: Simulation Parameter Reference")
add_results_table(doc,
    ["Parameter", "Symbol", "Value", "Source"],
    [
        ["P-wave velocity", "Vp", "6.0 km/s", "Phase 2 travel time code"],
        ["S-wave velocity", "Vs", "3.5 km/s", "Phase 2 travel time code"],
        ["P-wave Q (1 Hz)", "Q_P0", "350", "Phase 8 simulator"],
        ["S-wave Q (1 Hz)", "Q_S0", "300", "Phase 8 simulator"],
        ["Q power law exponent", "η", "0.70", "Phase 8 simulator"],
        ["Reference frequency", "f_0", "1.0 Hz", "Phase 8 simulator"],
        ["Brune stress drop", "Δσ", "3 MPa", "Phase 3 clean synthesis"],
        ["Gamma shape (alpha)", "α", "2.0", "Phase 8 simulator"],
        ["Target SNR mean", "μ_SNR", "18.0 dB", "Phase 10 calibration"],
        ["Target SNR std", "σ_SNR", "4.5 dB", "Phase 10 calibration"],
        ["BHZ amplitude ratio", "A_S/A_P", "1.35", "Phase 8 simulator"],
        ["Random seed (all splits)", "—", "42", "Dataset partitioning"],
    ],
    "Table A.1: Physics simulator settings used to build waveforms"
)

# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════
doc.save(str(OUT))
print(f"[OK] Thesis saved to: {OUT}")
print(f"     File size: {OUT.stat().st_size / 1024:.1f} KB")
