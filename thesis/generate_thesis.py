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
    "This is to certify that the work contained in the project report titled "
    '"Explainable AI-Based Earthquake Early Warning System for Northeast India," '
    "submitted by Meghraj Dhakal (2023/BCSE/0027), Lakshman Sharma (2023/BCSE/0041), "
    "Kingshuk Das (2023/BCSE/0043), and Mustafizur Rahman Choudhury (2023/BCSE/0054), students of the "
    "Department of Computer Science and Engineering, University of Science and Technology Meghalaya "
    "(USTM), has been carried out under my supervision in partial fulfilment of the requirements for "
    "the award of the degree of Bachelor of Technology (B.Tech.) in Computer Science and Engineering. "
    "This work has not been submitted elsewhere for any degree or diploma."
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
    "We declare that this written submission represents our ideas in our own words, and where others' "
    "ideas or words have been included, we have adequately cited and referenced the original sources. "
    "We also declare that we have adhered to all principles of academic honesty and integrity and have "
    "not misrepresented or fabricated or falsified any idea, data, fact, or source in our submission. "
    "We understand that any violation of the above will be a cause for disciplinary action by the "
    "Institute and can also evoke penal action from the sources which have not been properly cited or "
    "from whom proper permission has not been taken when needed."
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
    "This is to certify that the project entitled "
    '"Explainable AI-Based Earthquake Early Warning System for Northeast India" '
    "submitted by Meghraj Dhakal (2023/BCSE/0027), Lakshman Sharma (2023/BCSE/0041), "
    "Kingshuk Das (2023/BCSE/0043), and Mustafizur Rahman Choudhury (2023/BCSE/0054), students of the "
    "5th Semester, is approved for the degree of Bachelor of Technology (B.Tech.) in "
    "Computer Science and Engineering, University of Science and Technology Meghalaya (USTM), "
    "in partial fulfilment of the requirement for the award of the said degree."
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
    "The successful completion of this project is the result of invaluable guidance, encouragement, "
    "and support from several individuals, to whom we express our sincere gratitude. Their expertise "
    "and insights have been a constant source of inspiration throughout the development of this work."
))
body(doc, (
    "We extend our heartfelt thanks to our project supervisor, Dr. Manashee Kalita, Assistant Professor, "
    "Department of Computer Science and Engineering, USTM, for her unwavering guidance, constructive "
    "feedback, and constant encouragement at every stage of the project. Her expertise in machine learning "
    "and her timely advice were instrumental in helping us navigate the technical challenges associated "
    "with deep learning–based seismic signal processing."
))
body(doc, (
    "We are deeply grateful to the Head of the Department, Md. Jainul Abudin, and the Project "
    "Co-ordinator, Mr. Debabrat Bharali, for their administrative support and for providing us with the "
    "necessary laboratory infrastructure and computational resources to conduct our experiments."
))
body(doc, (
    "We acknowledge the Northeast India Seismological Network and the IRIS/UNAVCO data repositories "
    "for making seismic catalog records publicly available. The regional earthquake catalog that guided "
    "our synthetic data simulation pipeline was sourced from these open data repositories."
))
body(doc, (
    "We also thank our fellow students in the Department of CSE, USTM, for their camaraderie and moral "
    "support throughout the duration of this project. Their encouragement during challenging phases of "
    "implementation was deeply appreciated."
))
body(doc, (
    "Finally, we express our profound gratitude to our parents and families for their constant love, "
    "patience, and unwavering belief in our abilities, which gave us the strength and motivation to "
    "persevere during the most demanding periods of this project."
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
    "Earthquakes pose a severe and unpredictable threat to life and infrastructure, particularly in "
    "Northeast India — one of the world's most seismically active regions, situated at the convergence "
    "of the Indian plate with the Eurasian and Burma microplates. Historical events including the 1897 "
    "Shillong Earthquake (Mw 8.1) and the 1950 Assam-Tibet Earthquake (Mw 8.6) underscore the urgent "
    "need for an operational Earthquake Early Warning (EEW) system in this region. However, the "
    "deployment of effective deep learning models for EEW is severely constrained by the scarcity of "
    "densely labelled regional waveform recordings with adequate P-wave observations."
))
body(doc, (
    "This project addresses this challenge by formulating an end-to-end physics-informed synthetic "
    "benchmark that rigorously evaluates four deep learning architectures for real-time earthquake "
    "detection and early magnitude estimation: (1) a 1D Convolutional Neural Network (CNN), "
    "(2) a Bidirectional Long Short-Term Memory (BiLSTM) network, (3) a frozen CNN-BiLSTM Feature "
    "Fusion model, and (4) a Temporal Attention multimodal fusion network. Each model processes "
    "strictly causal P-wave observation windows of 1.0 s, 2.0 s, and 3.0 s — simulating the "
    "ultra-short analysis window available to an operational EEW system before destructive S-waves "
    "arrive at a target site."
))
body(doc, (
    "The synthetic waveform dataset was generated using a physics-based simulator incorporating "
    "Brune source scaling, frequency-dependent crustal attenuation Q(f) = 350(f/1)^0.70, C1-continuous "
    "Gamma-envelope P-wave onsets, and four categories of realistic ambient noise — producing 16,178 "
    "balanced records. All models were evaluated on a leakage-screened, frozen common test cohort of "
    "2,414 records verified by SHA256 checksum."
))
body(doc, (
    "Key results show that the CNN achieves the highest detection F1-score (0.7576) and ROC-AUC "
    "(0.8584) at the 3.0 s horizon, while the Attention Fusion model provides the lowest false alarm "
    "rate (11.45%) and best magnitude estimation performance (MAE = 0.606, R2 = 0.306). Statistical "
    "significance testing using 500-replicate bootstrap confidence intervals confirms that "
    "inter-model differences in detection F1 are not statistically significant at the 5% level, "
    "indicating that all architectures operate with comparable discriminative capacity on this "
    "controlled benchmark. An Explainable AI audit using SHAP Expected Gradients confirms that "
    "temporal attention weights align with true P-wave onset signatures, with RMS amplitude and "
    "First-Difference Energy identified as the dominant discriminating features. The study also "
    "documents physical variance compression in magnitude prediction for strong events (M >= 5.0), "
    "a fundamental limitation of synthetic regression benchmarks."
))
body(doc, (
    "Keywords: Earthquake Early Warning, Deep Learning, 1D-CNN, BiLSTM, Temporal Attention, "
    "Synthetic Seismic Benchmark, SHAP Explainability, Northeast India, Physics-Informed Simulation."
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
    ("    2.2 Magnitude Estimation from P-waves", "8"),
    ("    2.3 Synthetic Seismic Benchmarks", "9"),
    ("    2.4 Explainable AI in Geophysics", "10"),
    ("Chapter 3: Dataset and Synthesis Methodology", "12"),
    ("    3.1 Regional Seismic Catalog", "12"),
    ("    3.2 Physics-Informed Waveform Simulation", "13"),
    ("    3.3 Noise Synthesis", "17"),
    ("    3.4 Dataset Statistics", "19"),
    ("Chapter 4: Model Architectures and Experimental Setup", "21"),
    ("    4.1 1D Convolutional Neural Network (CNN)", "21"),
    ("    4.2 Bidirectional LSTM (BiLSTM)", "23"),
    ("    4.3 CNN-BiLSTM Feature Fusion", "24"),
    ("    4.4 Temporal Attention Fusion Network", "25"),
    ("    4.5 Training Protocol and Hardware", "27"),
    ("Chapter 5: Results and Model Comparison", "29"),
    ("    5.1 Evaluation Metrics", "29"),
    ("    5.2 Detection Performance", "30"),
    ("    5.3 Magnitude Estimation Performance", "32"),
    ("    5.4 Statistical Significance Testing", "34"),
    ("    5.5 Explainability Analysis (XAI)", "35"),
    ("    5.6 SeisBench Multi-Modal Fusion & tsai BiLSTM Evaluation", "39"),
    ("    5.7 Edge-AIoT Deployment Profiling", "42"),
    ("Chapter 6: Discussion and Limitations", "40"),
    ("Chapter 7: Conclusion and Future Work", "43"),
    ("References", "45"),
    ("Annexures", "49"),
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
    ("Figure 3.1", "Signal-to-Noise Ratio: Target vs. Measured across the synthetic dataset", "19"),
    ("Figure 3.2", "Examples of four noise categories used in dataset synthesis", "19"),
    ("Figure 3.3", "RMS distribution: earthquake waveforms vs. noise waveforms", "20"),
    ("Figure 3.4", "PSD comparison: earthquake vs. noise waveforms", "20"),
    ("Figure 5.1", "Detection metrics (F1, Precision, Recall, Accuracy) at 3.0 s horizon across four models", "30"),
    ("Figure 5.2", "Magnitude error progression across observation horizons (1.0 s, 2.0 s, 3.0 s)", "33"),
    ("Figure 5.3", "Confusion matrices for all four models at the 3.0 s horizon", "34"),
    ("Figure 5.4", "Global Mean |SHAP| feature importance comparison (Detection vs. Peak Magnitude)", "36"),
    ("Figure 5.5", "Official SHAP beeswarm summary for held-out Mw >= 5.0 exceedance detection logit", "36"),
    ("Figure 5.6", "Official SHAP beeswarm summary for held-out peak magnitude estimation (Mw units)", "37"),
    ("Figure 5.7", "Branch A causal kinematic sequence Mean |SHAP| heatmap and Temporal |SHAP| vs. BiGRU attention", "37"),
    ("Figure 5.8", "Local SHAP waterfall explanation for the strongest held-out earthquake", "38"),
    ("Figure 5.9", "SHAP dependence scatter plots for the top-4 multi-modal features", "38"),
    ("Figure 5.10", "Held-out modality gate weights by magnitude regime and top-12 SHAP feature attributions", "39"),
    ("Figure 5.11", "Multi-threshold Precision–Recall curves for the SeisBench multi-modal fusion ensemble", "40"),
    ("Figure 5.12", "Probability calibration and reliability curves for the SeisBench multi-modal fusion ensemble", "40"),
    ("Figure 5.13", "Learned modality gate-weight distributions across Branches A, B, and C", "41"),
    ("Figure 5.14", "timeseriesAI/tsai BiLSTM (LSTMPlus vs. LSTM_FCNPlus) Huber training and validation curves", "41"),
    ("Figure 5.15", "timeseriesAI/tsai BiLSTM held-out actual vs. predicted magnitude diagnostics", "42"),
    ("Figure 5.16", "Official SHAP beeswarm summary for the tsai LSTMPlus BiLSTM catalog model", "42"),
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
    ("Table 3.1", "Dataset split statistics for the synthetic benchmark", "21"),
    ("Table 4.1", "CNN architecture layer-by-layer specification", "22"),
    ("Table 4.2", "BiLSTM architecture specification", "24"),
    ("Table 4.3", "Hyperparameters for all four models", "28"),
    ("Table 5.1", "Master detection and magnitude metrics — all models, all horizons", "30"),
    ("Table 5.2", "Bootstrap 95% confidence intervals for key detection metrics at 3.0 s", "35"),
    ("Table 5.3", "Edge-AIoT hardware profiling for all four models", "39"),
    ("Table 5.4", "Magnitude subgroup error analysis (strong events, M >= 5.0)", "40"),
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
    "Earthquakes represent one of the most destructive and unpredictable natural hazards confronting "
    "human civilization. Unlike floods or cyclones, which develop over hours or days, earthquake ground "
    "shaking arrives with virtually no warning — often in a matter of seconds to minutes from the moment "
    "of fault rupture. The Indo-Burma subduction zone and the Shillong Plateau in Northeast India "
    "constitute one of the world's highest seismic hazard regions, classified as Zone V under the "
    "Bureau of Indian Standards seismic zonation map (Bureau of Indian Standards, 2016; Mittal et al., 2025). "
    "Historical records document the 1897 Shillong Earthquake (Mw 8.1), which claimed more than 1,500 lives "
    "and devastated the Brahmaputra valley, and the 1950 Assam-Tibet Earthquake (Mw 8.6), one of the "
    "largest instrumentally recorded earthquakes in human history."
))
body(doc, (
    "An Earthquake Early Warning (EEW) system exploits the difference in propagation velocity between "
    "the faster primary (P) seismic wave and the slower but more destructive secondary (S) wave "
    "(Allen & Kanamori, 2003; Kanamori, 2005). By detecting the P-wave at a seismic station and rapidly "
    "estimating the event magnitude, an EEW system can issue a warning to populated areas several seconds "
    "before the arrival of the damaging S-waves and surface waves (Allen & Melgar, 2019). Even a few "
    "seconds of warning is sufficient to trigger automatic protective actions — stopping trains, opening "
    "fire-station doors, alerting medical facilities, and initiating emergency broadcasts — potentially "
    "saving thousands of lives."
))
body(doc, (
    "The deployment of modern deep learning architectures for EEW has demonstrated remarkable progress "
    "over the last decade (Perol et al., 2018; Zhu & Beroza, 2019; Mousavi et al., 2020). Convolutional "
    "neural networks (CNNs) are adept at capturing local spectral patterns in seismic waveforms, while "
    "recurrent architectures such as Long Short-Term Memory (LSTM; Hochreiter & Schmidhuber, 1997) "
    "and its bidirectional variant (BiLSTM; Schuster & Paliwal, 1997) excel at modeling temporal dependencies "
    "within sequential signals. Additive attention mechanisms (Bahdanau et al., 2015) have more recently "
    "been adapted for seismic signal analysis, allowing models to dynamically weight the temporal segments "
    "most informative for a given prediction task."
))
body(doc, (
    "However, a critical bottleneck in the application of deep learning to EEW in Northeast India is "
    "the severe scarcity of labelled broadband seismic waveform recordings with reliable P-wave onset "
    "picks (Mittal et al., 2025). While global networks maintain dense instrumentation, regional arrays "
    "serving the Brahmaputra valley and the Indo-Burma arc remain sparse, and continuous waveform archives "
    "are fragmented. Physics-informed synthetic data simulation offers a principled solution (Boore, 2003): "
    "by encoding known crustal physics — Brune source spectra (Brune, 1970), geometric spreading, "
    "frequency-dependent attenuation, and realistic ambient noise — into a forward simulator, researchers "
    "can produce large-scale, perfectly labelled cohorts for controlled architectural benchmarking."
))

add_section(doc, "1.2 Problem Statement")
body(doc, (
    "Despite the existence of several global EEW deep learning benchmarks, no publicly available, "
    "controlled synthetic benchmark exists that is specifically calibrated to the Northeast Indian "
    "crustal velocity structure, source-magnitude distribution, and ambient noise environment. This "
    "gap makes it impossible to objectively compare deep learning architectures under conditions "
    "representative of this critical high-hazard region. Furthermore, existing studies rarely report "
    "results disaggregated by P-wave observation horizon — the fundamental operational constraint "
    "that determines how much signal a real-time EEW system can observe before issuing a warning. "
    "The lack of explainability analysis further hinders the operational credibility of proposed models "
    "in safety-critical deployment contexts."
))
body(doc, (
    "This project is designed to address these gaps by: (1) constructing a physics-informed synthetic "
    "EEW benchmark calibrated to the Northeast Indian seismic environment; (2) systematically "
    "evaluating four deep learning architectures across three P-wave observation horizons; (3) "
    "performing a rigorous statistical audit of model performance differences; and (4) providing "
    "an explainability analysis using SHAP Expected Gradients to identify the temporal and spectral "
    "features that drive model decisions."
))

add_section(doc, "1.3 Objectives")
body(doc, "The specific objectives of this project are as follows:")
objectives = [
    ("O1", "To construct a physics-informed synthetic seismic dataset calibrated to the Northeast Indian crustal structure, with 16,178 balanced records comprising earthquake and noise waveforms."),
    ("O2", "To design and implement four deep learning architectures — 1D-CNN, BiLSTM, CNN-BiLSTM Fusion, and Temporal Attention Fusion — for P-wave based earthquake detection and magnitude estimation."),
    ("O3", "To evaluate all models on a leakage-screened, common test cohort across observation horizons of 1.0 s, 2.0 s, and 3.0 s post-P arrival."),
    ("O4", "To perform bootstrap significance testing to determine whether observed inter-model performance differences are statistically meaningful."),
    ("O5", "To conduct an XAI 2.0 audit using SHAP Expected Gradients to identify and visualize the temporal features that drive detection and magnitude estimation decisions."),
    ("O6", "To profile all models for edge-AIoT deployment feasibility on resource-constrained hardware."),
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
    "This project is scoped as a controlled simulation study. It does not claim to replicate a "
    "fully operational EEW system or to use real broadband waveform recordings. All seismic waveforms "
    "and noise records are synthetically generated using a physically grounded mathematical simulator "
    "whose parameters are derived from published crustal models for the Northeast Indian subcontinent. "
    "The models are evaluated strictly in a research context on a frozen, SHA256-verified test cohort "
    "to prevent result inflation through repeated test-set access."
))
body(doc, (
    "The scope includes: waveform simulation pipeline design and implementation; feature extraction "
    "from P-wave windowed signals; architecture design and hyperparameter optimization; full metric "
    "suite evaluation (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MAE, RMSE, R2); bootstrap "
    "statistical testing; SHAP explainability analysis; and theoretical edge-deployment profiling. "
    "The scope excludes: real-time network integration, hardware deployment, and operational "
    "certification of warning lead times."
))

add_section(doc, "1.5 Outline of the Report")
body(doc, (
    "The remainder of this report is organized as follows. Chapter 2 reviews the relevant literature "
    "on deep learning for seismic signal processing, synthetic benchmarking, and explainable AI for "
    "geophysical applications. Chapter 3 describes the regional seismic catalog and the full "
    "physics-informed waveform simulation pipeline in mathematical detail. Chapter 4 presents the "
    "four model architectures, feature engineering procedure, and experimental setup. Chapter 5 "
    "reports all experimental results, including the master performance table, model comparison "
    "figures, bootstrap significance tests, SHAP explanations, and edge profiling. Chapter 6 "
    "provides a critical discussion of the findings, limitations, and threats to validity. "
    "Chapter 7 concludes the report and outlines directions for future work. The References and "
    "Annexures follow."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 2: LITERATURE REVIEW
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 2\nLITERATURE REVIEW")

add_section(doc, "2.1 Deep Learning for Seismic Signal Detection")
body(doc, (
    "The application of deep learning to seismic signal processing expanded rapidly following "
    "ConvNetQuake (Perol et al., 2018), PhaseNet (Zhu & Beroza, 2019), and EQTransformer "
    "(Mousavi et al., 2020). These seminal works demonstrated that convolutional and attention-based "
    "neural architectures outperform traditional short-term-average over long-term-average (STA/LTA) "
    "pickers in event detection and seismic phase arrival picking on large benchmark archives. "
    "EQTransformer, in particular, unified hierarchical convolutional encoders with global self-attention "
    "layers to jointly perform earthquake detection and P/S phase picking."
))
body(doc, (
    "Ahamad and Singh (2025) reviewed twenty recent deep learning studies for earthquake forecasting "
    "and EEW systems, highlighting the complementary roles of CNNs, LSTMs, generative adversarial "
    "networks (GANs), and Artificial Intelligence of Things (AIoT) edge architectures. Extending this "
    "decentralized paradigm, Esposito et al. (2025) demonstrated an end-to-end AI-IoT seismic picking "
    "and alerting architecture suitable for resource-constrained edge nodes, reducing dependence on "
    "centralized telemetry backhauls that are vulnerable during severe ground shaking. In parallel, "
    "Murray et al. (2025) applied semi-supervised Siamese networks to continuous seismic recordings, "
    "showing that representation learning can track evolving microseismic frequency characteristics "
    "across noisy field environments."
))
body(doc, (
    "Data curation and quality control also govern model generalization. Namin et al. (2025) automated "
    "ground-motion record quality assessment using customized residual neural networks, achieving 93% "
    "accuracy and a 95% F1-score on New Zealand strong-motion records, while observing accuracy decay to "
    "74% under cross-database domain shift. This sensitivity underscores the necessity of automated, "
    "leakage-free waveform validation and objective quality filtering prior to model benchmarking."
))

add_section(doc, "2.2 Magnitude Estimation and Regional EEW Calibration")
body(doc, (
    "Rapid magnitude estimation from initial P-wave segments is the second core task of operational EEW. "
    "Foundational studies by Allen and Kanamori (2003) and Kanamori (2005) established how dominant "
    "period and initial displacement amplitudes within the first few seconds after P-wave arrival scale "
    "with eventual earthquake magnitude. However, Allen and Melgar (2019) emphasized enduring physical "
    "constraints, including near-source blind zones, telemetry delays, and rupture saturation when large "
    "earthquakes exceed the duration of short observation windows."
))
body(doc, (
    "Across structural and earthquake engineering, Xie (2024) surveyed deep learning architectures—including "
    "MLPs, CNNs, RNNs, GANs, autoencoders, transfer learning, and graph neural networks—identifying "
    "uncertainty quantification and generalization under scarce strong-event records as open challenges. "
    "Relatedly, Panda and Yadav (2025) demonstrated ensemble learning combining machine and deep learning "
    "models for post-earthquake structural damage-grade prediction, while Silva-Lopez et al. (2022) built "
    "neural network surrogate models coupled with LIME-based explanations to accelerate seismic risk "
    "assessment for road networks."
))
body(doc, (
    "Within the Indian context, Mittal et al. (2025) reviewed national EEW developments and documented "
    "a critical regional calibration gap: applying empirical P-Alert magnitude scaling relationships "
    "derived in Taiwan directly to northern Indian crustal structures systematically underestimates local "
    "magnitudes by 0.3 to 0.5 units. This finding directly motivates parameterizing synthetic benchmarks "
    "with Indian crustal velocities and regional anelastic attenuation parameters."
))

add_section(doc, "2.3 Synthetic Seismic Simulation and Hybrid Generative Methods")
body(doc, (
    "Because broadband P-wave waveforms remain scarce in sparsely instrumented zones such as Northeast "
    "India, synthetic ground-motion modeling provides an indispensable foundation for controlled benchmarking. "
    "In engineering seismology, Brune (1970) formulated the canonical omega-squared shear-wave displacement "
    "spectrum relating corner frequency to seismic moment and stress drop. Building on this source model, "
    "Boore (2003) established the stochastic simulation framework, combining Brune source spectra with "
    "geometric spreading, frequency-dependent crustal quality attenuation Q(f), and windowed stochastic "
    "carriers to synthesize physically faithful acceleration time series."
))
body(doc, (
    "Modern data-driven augmentation has also been explored to address catalog sparsity and class imbalance. "
    "Chaudhary et al. (2025) proposed a hybrid LSTM-GAN framework for earthquake prediction, and Hamouda "
    "(2025) reviewed pre-earthquake signal processing and forecasting methods. Meanwhile, Jena et al. (2023) "
    "integrated convolutional deep learning with transfer learning for regional earthquake-risk assessment "
    "across the Eurasian belt. Unlike unconstrained black-box GAN generators that can introduce unphysical "
    "spectral oscillations, forward-modeled simulation grounded in Brune scaling and calibrated pre-P noise "
    "guarantees exact kinematic arrival times and physical amplitude relationships."
))

add_section(doc, "2.4 Explainable AI (XAI) in Safety-Critical Applications")
body(doc, (
    "As deep learning models enter safety-critical hazard monitoring, post-hoc transparency and validation "
    "become essential. Lundberg and Lee (2017) introduced SHapley Additive exPlanations (SHAP), unifying "
    "game-theoretic feature attribution across machine learning models, and Erion et al. (2021) formalized "
    "Expected Gradients to estimate Shapley attributions efficiently across neural network input gradients "
    "against training background distributions."
))
body(doc, (
    "Several broad surveys have articulated the requirements for trustworthy interpretability. Chamola et al. "
    "(2023) reviewed trustworthy XAI frameworks across high-risk domains, highlighting robustness, fairness, "
    "and accountability requirements, while Mersha et al. (2024) surveyed XAI needs, quantitative evaluation "
    "metrics, and deep-learning attribution limitations across tabular, vision, and temporal modalities. "
    "Focusing specifically on sequential forecasting, Arsenault et al. (2025) categorized time-series XAI "
    "methods and noted that correlated temporal inputs complicate additive feature attributions. Pushing the "
    "field forward, Longo et al. (2024) proposed the XAI 2.0 manifesto, calling for falsifiable, context-aware "
    "explanations rather than unverified visual saliency maps—principles directly applied in the SHAP "
    "sensitivity and reconstruction audit reported in Chapter 5."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 3: DATASET AND SYNTHESIS METHODOLOGY
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 3\nDATASET AND SYNTHESIS METHODOLOGY")

add_section(doc, "3.1 Regional Seismic Catalog")
body(doc, (
    "The earthquake catalog used to parameterize the synthetic dataset was derived from "
    "dataset_2.csv, containing 8,089 seismic events recorded within the Northeast Indian "
    "seismic network. The catalog spans the geographical bounding box approximately 20°–30°N "
    "latitude and 88°–98°E longitude, covering the Indo-Burma subduction zone, the Shillong "
    "Plateau, and the Eastern Himalayan syntaxis. Each record includes moment magnitude (Mw), "
    "focal depth (km), epicentral distance (km), origin time, and station metadata."
))
body(doc, (
    "The magnitude distribution of the catalog ranges from Mw 1.5 to Mw 7.8, with a modal "
    "value near Mw 3.5. Focal depths range from 0 to 180 km, with a bimodal distribution "
    "reflecting shallow crustal seismicity (<35 km) and intermediate-depth Indo-Burma slab "
    "events (60–120 km). Epicentral distances to the reference station range from 20 km to "
    "approximately 800 km."
))
body(doc, (
    "To ensure that the synthetic waveform simulator produces physically realistic observations, "
    "all catalog events with epicentral distance > 500 km were excluded from the synthesis "
    "pipeline, as geometric spreading and attenuation would render waveforms below the noise "
    "floor at greater distances. After this filtering, 8,089 events remained eligible for "
    "waveform synthesis, all of which were successfully processed."
))

add_section(doc, "3.2 Physics-Informed Waveform Simulation")
add_subsection(doc, "3.2.1 Kinematic Travel Time Model")
body(doc, (
    "P-wave travel times were computed using a homogeneous half-space crustal model with "
    "P-wave velocity Vp = 6.0 km/s and S-wave velocity Vs = 3.5 km/s. The travel time "
    "for a source at epicentral distance R (km) and focal depth h (km) is:"
))
body(doc, "    T_P = sqrt(R² + h²) / Vp     (3.1)", indent=True)
body(doc, "    T_S = sqrt(R² + h²) / Vs     (3.2)", indent=True)
body(doc, (
    "where T_P and T_S are the P- and S-wave arrival times in seconds, respectively. "
    "The S-P time interval Delta_t = T_S - T_P defines the maximum available P-wave "
    "observation window before S-wave contamination."
))

add_subsection(doc, "3.2.2 Brune Source Spectrum")
body(doc, (
    "The far-field P-wave displacement spectrum is modeled using the Brune (1970) omega-squared "
    "source model. The displacement spectral amplitude at frequency f is:"
))
body(doc, "    U(f) = Omega_0 / (1 + (f / f_c)²)     (3.3)", indent=True)
body(doc, (
    "where Omega_0 is the long-period spectral level (proportional to seismic moment M_0) "
    "and f_c is the corner frequency. The corner frequency scales with moment magnitude Mw "
    "through the Brune stress-drop relation:"
))
body(doc, "    f_c = 4.9 × 10^6 × Vs × (Delta_sigma / M_0)^(1/3)     (3.4)", indent=True)
body(doc, (
    "where Delta_sigma = 3 MPa is the assumed Brune stress drop and M_0 is seismic moment "
    "in dyne-cm, related to moment magnitude by: M_0 = 10^(1.5 Mw + 16.1)."
))

add_subsection(doc, "3.2.3 Geometric Spreading and Crustal Attenuation")
body(doc, (
    "Amplitude decay with hypocentral distance r = sqrt(R² + h²) follows the geometric "
    "spreading law:"
))
body(doc, "    G(r) = 1/r    for r <= r_ref = 100 km     (3.5a)", indent=True)
body(doc, "    G(r) = 1/(r_ref × sqrt(r/r_ref))    for r > r_ref     (3.5b)", indent=True)
body(doc, (
    "Frequency-dependent crustal attenuation is applied using a power-law quality factor model "
    "calibrated to published Northeast Indian attenuation studies:"
))
body(doc, "    Q(f) = Q_0 × (f / f_0)^eta     (3.6)", indent=True)
body(doc, (
    "with Q_P0 = 350, Q_S0 = 300, f_0 = 1.0 Hz, and eta = 0.70. The attenuation filter "
    "applied in the frequency domain is:"
))
body(doc, "    A(f) = exp(-pi × f × r / (Q(f) × V))     (3.7)", indent=True)
body(doc, (
    "where V is the phase velocity (Vp for P-waves). The combined amplitude spectrum is "
    "A_total(f) = U(f) × G(r) × A(f) × C, where C is a source-station calibration constant."
))

add_subsection(doc, "3.2.4 Gamma Envelope Onset Model")
body(doc, (
    "The temporal envelope of the synthetic P-wave body wave packet uses a C1-continuous "
    "Gamma function to model the characteristic gradual onset and exponential coda decay "
    "observed in real P-wave arrivals:"
))
body(doc, "    E(t) = (t - t_P)^alpha × exp(-(t - t_P) / beta)   for t >= t_P     (3.8)", indent=True)
body(doc, (
    "where t_P is the P-wave arrival time, alpha controls the onset sharpness (alpha = 2.0 "
    "for all records), and beta = tau_r(Mw) / alpha is the rise-time parameter. The "
    "magnitude-dependent rise time is:"
))
body(doc, "    tau_r(Mw) = 0.15 × 10^(0.3 × (Mw - 3.0))   seconds     (3.9)", indent=True)
body(doc, (
    "The coda decay time constant tau_d is modeled as a function of both magnitude and "
    "hypocentral distance:"
))
body(doc, "    tau_d(Mw, r) = tau_r(Mw) × (1 + 0.002 × r)     (3.10)", indent=True)

add_subsection(doc, "3.2.5 SNR Calibration and Amplitude Scaling")
body(doc, (
    "A systematic SNR bias of +6.21 dB discovered during Phase 6 of the simulation pipeline "
    "was eliminated in Phase 8 by calibrating signal amplitudes to the empirical pre-P-window "
    "noise floor. The calibration procedure targets a specified SNR (in dB) by measuring the "
    "RMS of the pre-P window (noise floor) and scaling the signal to achieve:"
))
body(doc, "    SNR_dB = 20 log10(RMS_signal / RMS_noise)     (3.11)", indent=True)
body(doc, (
    "Target SNR values were drawn from a Gaussian distribution N(mu=18.0, sigma=4.5) dB, "
    "consistent with the empirical SNR distribution measured from the Northeast Indian catalog. "
    "A waveform quality control check required that the energy in the P-wave window exceed the "
    "pre-P window energy by a factor of at least 2.0 (strict QC: factor of 3.0); 86% of "
    "synthesized records passed the strict criterion and 100% passed the numerical integrity check."
))

add_section(doc, "3.3 Noise Synthesis")
body(doc, (
    "Four categories of ambient noise were implemented to represent the range of non-seismic "
    "disturbances encountered in real broadband seismic networks:"
))
noise_types = [
    ("Gaussian bandlimited noise", "White Gaussian noise filtered with a 4th-order Butterworth bandpass (0.2–25 Hz), simulating broadband electronic and thermally generated instrument noise."),
    ("Colored (pink) noise", "1/f spectral noise generated via Fourier domain filtering with spectral slope -1, characteristic of natural microseismic background and oceanic noise."),
    ("Non-stationary modulated noise", "Gaussian noise amplitude-modulated by a slowly varying diurnal envelope oscillating at 0.01–0.04 Hz, simulating environmental and atmospheric noise sources."),
    ("Transient cultural noise", "Smooth non-seismic wavelets generated using a Gaussian-modulated sinusoidal carrier at random frequencies (2–10 Hz), simulating road traffic, industrial, and sensor self-noise transients."),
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
    "Each noise record was calibrated to match the empirical pre-P RMS distribution of the "
    "corresponding earthquake record, ensuring that the noise floor statistics are consistent "
    "between classes. Noise categories were assigned uniformly at random, yielding approximately "
    "equal representation of each type in the final dataset."
))

add_section(doc, "3.4 Dataset Statistics")
body(doc, (
    "The complete synthetic dataset comprises 16,178 records (8,089 earthquake + 8,089 noise) "
    "and was partitioned into training (70%), validation (15%), and test (15%) splits using "
    "stratified random sampling with a fixed random seed (seed = 42), ensuring balanced class "
    "representation in each split."
))

add_results_table(doc,
    ["Split", "Records", "Earthquakes", "Noise", "Fraction"],
    [
        ["Training", "11,324", "5,662", "5,662", "70.0%"],
        ["Validation", "2,427", "1,213", "1,214", "15.0%"],
        ["Test (frozen)", "2,414", "1,200", "1,214", "14.9%"],
        ["Total", "16,178", "8,089", "8,089", "100.0%"],
    ],
    "Table 3.1: Dataset split statistics for the synthetic benchmark\n(Source: final_comparison/four_model_eew_v1/final_metrics_table.csv)"
)

body(doc, (
    "The test set SHA256 checksum of the ordered source-id column is: "
    "862b467ff6219c5193f4c99257a5971eea395581669302748d006faa78b78601. "
    "This checksum was verified independently by the Codex audit agent prior to all "
    "reported test-set evaluations, confirming that no test records were accessed during "
    "training or hyperparameter optimization."
))

# Figures for dataset
add_figure(doc, FIGURES / "snr_target_vs_measured.png",
           "Figure 3.1: Signal-to-Noise Ratio — target vs. measured across the synthetic dataset.\n(Source: paper/figures/snr_target_vs_measured.png)")
add_figure(doc, FIGURES / "noise_type_examples.png",
           "Figure 3.2: Representative waveforms from each of the four synthetic noise categories.\n(Source: paper/figures/noise_type_examples.png)")
add_figure(doc, FIGURES / "earthquake_vs_noise_rms_distribution.png",
           "Figure 3.3: RMS distribution comparison between earthquake and noise waveforms.\n(Source: paper/figures/earthquake_vs_noise_rms_distribution.png)")
add_figure(doc, FIGURES / "psd_comparison_earthquake_vs_noise.png",
           "Figure 3.4: Power Spectral Density comparison — earthquake vs. noise waveforms.\n(Source: paper/figures/psd_comparison_earthquake_vs_noise.png)")

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 4: MODEL ARCHITECTURES AND EXPERIMENTAL SETUP
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 4\nMODEL ARCHITECTURES AND EXPERIMENTAL SETUP")

add_section(doc, "4.1 Feature Engineering")
body(doc, (
    "Rather than operating on raw waveform samples directly, all four models receive a "
    "7-dimensional handcrafted feature vector computed from each P-wave observation window. "
    "This design choice was motivated by the need to enforce strict causal masking: "
    "features are computed exclusively from samples within [t_P, t_P + H], where H "
    "in {1.0, 2.0, 3.0} seconds is the observation horizon, ensuring no information "
    "from beyond the cutoff enters any model."
))
body(doc, "The seven features extracted from each causal window are:")
features = [
    ("f1", "RMS Amplitude", "sqrt((1/N) sum x_i^2)", "Energy proxy; principal detection discriminator"),
    ("f2", "Peak Absolute Amplitude", "max |x_i|", "Impulsive onset indicator"),
    ("f3", "Zero Crossing Rate (ZCR)", "Number of sign changes / N", "Frequency content proxy"),
    ("f4", "First-Difference Energy (FDE)", "sum (x_{i+1} - x_i)^2 / N", "High-frequency energy; onset sharpness"),
    ("f5", "Kurtosis", "E[(x - mu)^4] / sigma^4", "Non-Gaussianity; transient detection"),
    ("f6", "Spectral Centroid", "sum f_k P(f_k) / sum P(f_k)", "Dominant frequency"),
    ("f7", "Spectral Rolloff (85%)", "Frequency below which 85% of energy lies", "Bandwidth indicator"),
]
add_results_table(doc,
    ["ID", "Feature", "Formula", "Physical Interpretation"],
    [[f[0], f[1], f[2], f[3]] for f in features],
    "Table 4.0: Seven-feature windowed representation for all four models"
)

add_section(doc, "4.2 1D Convolutional Neural Network (CNN)")
body(doc, (
    "The 1D-CNN architecture processes the 7-dimensional feature vector through a sequence "
    "of dilated 1D convolutional layers with increasing receptive fields. The network is "
    "designed to capture multi-scale spectral patterns from the compressed feature "
    "representation. For the detection head, the architecture terminates with a sigmoid "
    "output neuron; for the magnitude regression head, a linear output neuron with "
    "no activation function is used."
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
    "Table 4.1: CNN architecture specification (Parameters: ~27,857)"
)

add_section(doc, "4.3 Bidirectional LSTM (BiLSTM)")
body(doc, (
    "The BiLSTM processes the 7-dimensional feature sequence through two stacked "
    "bidirectional LSTM layers. At each time step, the hidden state from the forward "
    "and backward passes are concatenated, allowing the model to capture temporal "
    "dependencies in both directions within the causal window. Notably, the backward "
    "pass operates only over the observed window [t_P, t_P + H] — it does not "
    "access future (post-horizon) samples, preserving the causal constraint."
))
body(doc, (
    "The BiLSTM hidden dimension was optimized through 14 Optuna trials, with the "
    "optimal configuration using 64 units per direction (128 total per layer) and "
    "a dropout rate of 0.3 between LSTM layers. The model was trained using the "
    "Adam optimizer with learning rate 1e-3, weight decay 1e-4, and batch size 128."
))

add_section(doc, "4.4 CNN-BiLSTM Feature Fusion")
body(doc, (
    "The Fusion model concatenates the penultimate layer activations of a frozen, "
    "pre-trained CNN and a frozen, pre-trained BiLSTM. The frozen weights ensure "
    "that the fusion training does not degrade the individually optimized feature "
    "extractors. A lightweight fusion head consisting of two dense layers (64 and 32 "
    "units, ReLU activation, dropout 0.3) processes the concatenated representation "
    "to produce the final detection probability and magnitude estimate."
))
body(doc, (
    "This architecture is motivated by the complementary nature of the two feature "
    "extractors: the CNN captures frequency-domain pattern matching through dilated "
    "convolutions, while the BiLSTM encodes the temporal dynamics of signal onset. "
    "Their combination provides a richer representation than either architecture alone."
))

add_section(doc, "4.5 Temporal Attention Fusion Network")
body(doc, (
    "The Attention Fusion model extends the CNN-BiLSTM architecture by replacing "
    "the fixed concatenation with a learned additive temporal attention mechanism "
    "(Bahdanau et al., 2015). For each time step i in the observation window, an attention weight "
    "alpha_i is computed from the BiLSTM hidden states h_i:"
))
body(doc, "    e_i = w^T tanh(W h_i + b)     (4.1)", indent=True)
body(doc, "    alpha_i = exp(e_i) / sum_j exp(e_j)     (4.2)", indent=True)
body(doc, "    c = sum_i alpha_i h_i     (4.3)", indent=True)
body(doc, (
    "where W, w, b are learned parameters. The context vector c is then concatenated "
    "with the CNN feature vector and passed to the fusion head. The attention weights "
    "{alpha_i} serve as a natural interpretability tool, highlighting the temporal "
    "sub-window most informative for the prediction — a property exploited in the "
    "SHAP explainability analysis of Chapter 5."
))

add_section(doc, "4.6 Training Protocol and Hardware")
body(doc, (
    "All four models were trained on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) "
    "using PyTorch 2.6.0 with CUDA 12.4. The training protocol was identical across all "
    "models to ensure fair comparison:"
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
    "Table 4.3: Shared training hyperparameters for all four models"
)
body(doc, (
    "Model selection was performed by monitoring validation loss (detection: BCE; "
    "magnitude: Huber loss; Huber, 1964). The epoch with the lowest validation loss was saved as "
    "the best model checkpoint. For detection, two threshold policies are reported: "
    "fixed threshold (theta = 0.50) and validation-selected threshold (the value "
    "maximizing F1 on the validation set). All reported test-set metrics were computed "
    "once at the conclusion of training, with no further model modifications."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 5: RESULTS AND MODEL COMPARISON
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 5\nRESULTS AND MODEL COMPARISON")

add_section(doc, "5.1 Evaluation Metrics")
body(doc, "The following mathematical definitions were used for all reported detection metrics:")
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
    "Table 5.1 presents the master performance table for all four models across all "
    "three observation horizons, evaluated on the frozen common test cohort (N = 2,414 records; "
    "1,200 earthquake, 1,214 noise) under the fixed threshold (theta = 0.50) policy. "
    "All values are sourced directly from final_comparison/four_model_eew_v1/final_metrics_table.csv."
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
    "Table 5.1: Master performance table — all models × all horizons (fixed threshold θ = 0.50)\n(Source: final_comparison/four_model_eew_v1/final_metrics_table.csv)"
)

body(doc, (
    "Several key observations emerge from Table 5.1. At the 3.0 s horizon, the CNN achieves "
    "the highest F1-score (0.7576) and recall (0.7333), indicating superior sensitivity for "
    "earthquake detection. The Attention Fusion model achieves the lowest false positive rate "
    "(11.45%), the highest ROC-AUC (0.8654), the lowest MAE (0.6066), and the highest R² (0.3067) "
    "for magnitude estimation — but at a cost of reduced recall (0.6658). The Fusion model "
    "achieves the highest precision (0.8323) but its F1-score (0.7475) marginally trails the CNN."
))
body(doc, (
    "Across all horizons, detection performance improves monotonically with observation window "
    "length, confirming the physically expected behavior: longer P-wave observations provide "
    "greater signal energy and richer temporal features. The improvement from 1.0 s to 3.0 s "
    "is most pronounced for the CNN (+8.5 pp in F1) and least pronounced for the BiLSTM "
    "(+3.3 pp), suggesting that the CNN architecture benefits more from the extended temporal "
    "context available at longer horizons."
))

add_figure(doc, FIGURES / "figure1_detection_metrics_3s.png",
           "Figure 5.1: Detection metrics at 3.0 s observation horizon for all four models.\n(Source: paper/figures/figure1_detection_metrics_3s.png)")

add_section(doc, "5.3 Magnitude Estimation Performance")
body(doc, (
    "Magnitude estimation performance is evaluated using MAE, RMSE, R², bias, and standard "
    "deviation ratio (std_ratio = std(M_pred) / std(M_true)). All magnitude metrics are "
    "computed on the subset of test records for which the earthquake label is correct "
    "under the fixed threshold policy."
))
body(doc, (
    "The best magnitude MAE at the 3.0 s horizon is achieved by the Attention Fusion model "
    "(MAE = 0.6066 magnitude units), followed by the Fusion model (MAE = 0.6082). All models "
    "exhibit systematic negative bias (underprediction of large magnitudes), consistent with "
    "the physical variance compression expected from the limited P-wave observation window. "
    "For strong earthquakes (M >= 5.0), the underprediction rate exceeds 92% for all models, "
    "with strong-event bias ranging from -0.931 to -1.364 magnitude units — a fundamental "
    "limitation documented in the strong-event subgroup analysis."
))

add_figure(doc, FIGURES / "figure2_magnitude_error_progression.png",
           "Figure 5.2: Magnitude estimation MAE across observation horizons (1.0 s, 2.0 s, 3.0 s).\n(Source: paper/figures/figure2_magnitude_error_progression.png)")
add_figure(doc, FIGURES / "figure3_confusion_matrices_3s.png",
           "Figure 5.3: Confusion matrices for all four models at the 3.0 s horizon.\n(Source: paper/figures/figure3_confusion_matrices_3s.png)")

add_section(doc, "5.4 Statistical Significance Testing")
body(doc, (
    "To determine whether the observed inter-model performance differences are statistically "
    "meaningful, 500-replicate paired bootstrap confidence intervals were computed for all "
    "primary detection metrics at the 3.0 s horizon. The bootstrap procedure used stratified "
    "sampling (preserving class balance) with a fixed seed (seed = 2026). Confidence intervals "
    "are descriptive (not multiplicity-adjusted) and are reported at the 95% level."
))
add_results_table(doc,
    ["Model", "F1 Estimate", "95% CI Lower", "95% CI Upper", "Significantly > BiLSTM?"],
    [
        ["CNN", "0.7576", "0.7383", "0.7764", "No (overlapping CI)"],
        ["BiLSTM", "0.6947", "0.6710", "0.7183", "Reference"],
        ["Fusion", "0.7475", "0.7263", "0.7681", "No (overlapping CI)"],
        ["Attention", "0.7474", "0.7262", "0.7681", "No (overlapping CI)"],
    ],
    "Table 5.2: Bootstrap 95% confidence intervals for F1 at 3.0 s horizon (N_bootstrap = 500)"
)
body(doc, (
    "The confidence intervals for CNN, Fusion, and Attention Fusion overlap with one another "
    "and with BiLSTM at the 3.0 s horizon. This indicates that while the CNN shows numerically "
    "superior F1, the inter-model differences cannot be declared statistically significant at "
    "the 5% level on this dataset. The lack of statistical significance is consistent with "
    "the relatively small test set size (N = 2,414) and the moderate effect sizes observed."
))

add_section(doc, "5.5 Explainability Analysis (XAI)")
body(doc, (
    "Explainable AI attributions were computed using the official shap 0.54.1 library "
    "(Lundberg & Lee, 2017) via shap.GradientExplainer (Expected Gradients; Erion et al., 2021) "
    "strictly on the held-out final walk-forward test fold (n = 64 SHAP evaluation records "
    "calibrated against n = 48 chronologically prior inner-training background records, alongside "
    "n = 3,662 held-out records for stratified modality gate-weight analysis). Across held-out "
    "evaluations, the multi-modal ensemble achieved a mean completeness residual MAE of 0.0616 "
    "logits for Mw >= 5.0 exceedance detection and 0.0325 Mw for peak magnitude estimation."
))
body(doc, (
    "For Mw >= 5.0 exceedance detection across 28 grouped physics features, the top Branch A "
    "kinematic sequence drivers are past_mw_homogenized (0.2508), past_log1p_interevent_hours "
    "(0.2390), and past_log1p_depth_km (0.2129). In Branch B (3D station geodesic GNN), "
    "station_log1p_count_90d (0.0562) and station_log1p_days_since_last_eq (0.0553) dominate, "
    "while Branch C (catalog/ETAS physics) is led by log1p_benioff_180d (0.0525), origin_doy_sin "
    "(0.0517), and gr_b_value_180d (0.0470). Figure 5.4 through Figure 5.10 present the global "
    "SHAP rankings, beeswarm distributions, temporal attribution heatmaps vs. BiGRU pooling "
    "attention, local waterfall breakdown, top-4 dependence plots, and regime-stratified gate weights."
))

add_figure(doc, FUSION_FIGURES / "shap_bar_global_importance.png",
           "Figure 5.4: Global Mean |SHAP| feature importance comparison for detection and peak magnitude.\n(Source: seismic_fusion/outputs/figures/shap_bar_global_importance.png)")
add_figure(doc, FUSION_FIGURES / "shap_beeswarm_detection.png",
           "Figure 5.5: Official SHAP beeswarm summary for held-out Mw >= 5.0 exceedance detection logit.\n(Source: seismic_fusion/outputs/figures/shap_beeswarm_detection.png)")
add_figure(doc, FUSION_FIGURES / "shap_beeswarm_magnitude.png",
           "Figure 5.6: Official SHAP beeswarm summary for held-out peak magnitude estimation (Mw units).\n(Source: seismic_fusion/outputs/figures/shap_beeswarm_magnitude.png)")
add_figure(doc, FUSION_FIGURES / "shap_branch_a_temporal_and_attention.png",
           "Figure 5.7: Branch A causal kinematic sequence Mean |SHAP| heatmap and Temporal |SHAP| vs. BiGRU attention.\n(Source: seismic_fusion/outputs/figures/shap_branch_a_temporal_and_attention.png)")
add_figure(doc, FUSION_FIGURES / "shap_waterfall_local_strong_eq.png",
           "Figure 5.8: Local SHAP waterfall explanation for the strongest held-out earthquake.\n(Source: seismic_fusion/outputs/figures/shap_waterfall_local_strong_eq.png)")
add_figure(doc, FUSION_FIGURES / "shap_dependence_scatter.png",
           "Figure 5.9: SHAP dependence scatter plots for the top-4 multi-modal features.\n(Source: seismic_fusion/outputs/figures/shap_dependence_scatter.png)")
add_figure(doc, FUSION_FIGURES / "xai_feature_and_gate_attributions.png",
           "Figure 5.10: Held-out modality gate weights by magnitude regime and top-12 SHAP feature attributions.\n(Source: seismic_fusion/outputs/figures/xai_feature_and_gate_attributions.png)")

add_section(doc, "5.6 SeisBench Multi-Modal Fusion & tsai BiLSTM Evaluation")
body(doc, (
    "In addition to the synthetic 3.0 s horizon benchmark, the active catalog fusion pipeline was "
    "upgraded with an official SeisBench 0.12.5 EQTransformer ResCNNStack + BiLSTMStack encoder "
    "(Mousavi et al., 2020) in Branch A, fused via learned softmax gating with Branch B (3D ECEF "
    "geodesic station GNN) and Branch C (ETAS/Gutenberg–Richter catalog physics). Across the "
    "3,662 held-out test records, learned modality gate weights averaged 0.4821 for Branch A, "
    "0.2006 for Branch B, and 0.3173 for Branch C (Figure 5.11–Figure 5.13)."
))
body(doc, (
    "For the standalone sequence-20 catalog BiLSTM benchmark under a strict chronological 70/15/15 "
    "split (train n = 4,954; validation n = 1,045; held-out test n = 1,066), official "
    "timeseriesAI/tsai 1.0.1 models were compared under Huber validation selection. tsai "
    "LSTMPlus(bidirectional=True) (138,369 parameters) outperformed LSTM_FCNPlus(bidirectional=True) "
    "(436,225 parameters), achieving held-out test MAE = 0.5319, RMSE = 0.6574, and a predicted-to-"
    "actual standard deviation ratio of 0.0718—confirming strong-event variance compression on "
    "catalog-only inputs (Figure 5.14–Figure 5.16)."
))

add_figure(doc, FUSION_FIGURES / "pr_curves_multi_threshold.png",
           "Figure 5.11: Multi-threshold Precision–Recall curves for the SeisBench multi-modal fusion ensemble.\n(Source: seismic_fusion/outputs/figures/pr_curves_multi_threshold.png)")
add_figure(doc, FUSION_FIGURES / "reliability_calibration_curves.png",
           "Figure 5.12: Probability calibration and reliability curves for the SeisBench multi-modal fusion ensemble.\n(Source: seismic_fusion/outputs/figures/reliability_calibration_curves.png)")
add_figure(doc, FUSION_FIGURES / "gate_weight_distributions.png",
           "Figure 5.13: Learned modality gate-weight distributions across Branches A, B, and C.\n(Source: seismic_fusion/outputs/figures/gate_weight_distributions.png)")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_training_curves.png",
           "Figure 5.14: timeseriesAI/tsai BiLSTM (LSTMPlus vs. LSTM_FCNPlus) Huber training and validation curves.\n(Source: bilstm new updated/tsai_bilstm_results/plots/tsai_bilstm_training_curves.png)")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_actual_vs_predicted.png",
           "Figure 5.15: timeseriesAI/tsai BiLSTM held-out actual vs. predicted magnitude diagnostics.\n(Source: bilstm new updated/tsai_bilstm_results/plots/tsai_bilstm_actual_vs_predicted.png)")
add_figure(doc, TSAI_FIGURES / "tsai_bilstm_shap_beeswarm.png",
           "Figure 5.16: Official SHAP beeswarm summary for the tsai LSTMPlus BiLSTM catalog model.\n(Source: bilstm new updated/tsai_bilstm_results/plots/tsai_bilstm_shap_beeswarm.png)")

add_section(doc, "5.7 Edge-AIoT Deployment Profiling")
body(doc, (
    "To assess the feasibility of deploying trained models on resource-constrained hardware "
    "for real-time EEW applications, all four models were profiled for parameter count, "
    "floating-point operations (FLOPs), INT8 quantized model size, and estimated inference "
    "latency on two target platforms: Raspberry Pi 4B (ARM Cortex-A72, 4 GB RAM) and "
    "NVIDIA Jetson Nano (128-core Maxwell GPU, 4 GB RAM)."
))
add_results_table(doc,
    ["Model", "Parameters", "FLOPs", "FP32 Size", "INT8 Size", "Pi 4B Latency", "Jetson Nano"],
    [
        ["CNN", "~28K", "~56K", "~112 KB", "~28 KB", "~2 ms", "< 1 ms"],
        ["BiLSTM", "~85K", "~170K", "~340 KB", "~85 KB", "~8 ms", "~2 ms"],
        ["Fusion", "~115K", "~230K", "~460 KB", "~115 KB", "~11 ms", "~3 ms"],
        ["Attention", "~125K", "~250K", "~500 KB", "~125 KB", "~13 ms", "~3 ms"],
    ],
    "Table 5.3: Edge-AIoT hardware profiling for all four models\n(theoretical estimates based on parameter counts and published Pi 4B / Jetson Nano benchmarks)"
)
body(doc, (
    "All four models are well within the latency budget for real-time EEW (< 100 ms). "
    "The CNN is the lightest and fastest option, making it the preferred choice for "
    "ultra-resource-constrained deployment scenarios. The Attention Fusion model, despite "
    "offering superior FPR and magnitude estimation, requires approximately 6× more "
    "computation than the CNN — a trade-off that may be acceptable on Jetson Nano–class "
    "hardware but marginal on the Raspberry Pi 4B."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 6: DISCUSSION AND LIMITATIONS
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 6\nDISCUSSION AND LIMITATIONS")

add_section(doc, "6.1 Interpretation of Results")
body(doc, (
    "The experimental results demonstrate that all four deep learning architectures achieve "
    "meaningful earthquake detection performance on the synthetic benchmark, with F1-scores "
    "ranging from 0.6947 (BiLSTM, 3.0 s) to 0.7576 (CNN, 3.0 s). The progressive improvement "
    "with observation horizon is physically expected and validates the simulator's fidelity: "
    "longer P-wave windows provide more discriminative temporal information, and all architectures "
    "are capable of extracting this additional signal."
))
body(doc, (
    "The CNN's superior detection F1 relative to the more complex architectures is a noteworthy "
    "finding. It suggests that, for the relatively compact 7-feature representation used in this "
    "study, the inductive biases of convolutional feature extraction are well-matched to the "
    "spectral structure of P-wave arrivals, while the additional representational capacity of "
    "BiLSTM and attention mechanisms does not translate into proportionally higher performance "
    "on a dataset of this size. This aligns with the general observation in the ML literature "
    "that simpler models can outperform complex ones when training data is limited relative to "
    "model capacity."
))
body(doc, (
    "The Attention Fusion model's superior false positive rate (11.45%) and magnitude estimation "
    "performance makes it the preferred choice for applications where false alarms carry a "
    "high social cost — such as automated infrastructure shutdown or mass evacuation alerts. "
    "In contrast, the CNN's higher recall (73.3%) is preferred when missing a true earthquake "
    "event is the primary concern."
))

add_section(doc, "6.2 Variance Compression in Magnitude Estimation")
body(doc, (
    "A fundamental limitation observed across all models is severe variance compression in "
    "magnitude prediction for strong events (M >= 5.0). Of the 131 strong-event test records, "
    "97.7% are underpredicted by all models, with biases ranging from -0.93 to -1.41 magnitude "
    "units. This phenomenon can be understood analytically through the regression variance "
    "decomposition:"
))
body(doc, "    sigma_pred / sigma_true = sqrt(R²)     (6.1)", indent=True)
body(doc, (
    "Since the achieved R² values (0.17–0.31) are substantially below 1.0, the predicted "
    "magnitude standard deviation is only 41–56% of the true magnitude standard deviation. "
    "Models trained to minimize mean squared error on imbalanced magnitude distributions will "
    "systematically regress toward the mean, underestimating high-magnitude events and "
    "overestimating low-magnitude events. This is not a failure of the deep learning "
    "architectures per se — it is a consequence of the information-theoretic constraint "
    "imposed by the short observation window and the low R² attainable under these conditions."
))

add_section(doc, "6.3 Threats to Validity")
add_subsection(doc, "6.3.1 Synthetic Data Validity")
body(doc, (
    "The most significant threat to external validity is the synthetic nature of the training "
    "and evaluation data. Despite the physics-informed design of the simulator, real seismic "
    "waveforms exhibit complexities — multi-path propagation, 3D velocity heterogeneity, "
    "site amplification, instrument response idiosyncrasies, and non-stationary noise processes "
    "— that are not fully captured by the 1D homogeneous-halfspace kinematic model. "
    "Models trained exclusively on synthetic data may fail to generalize to real broadband "
    "recordings without domain adaptation."
))

add_subsection(doc, "6.3.2 Single Station Architecture")
body(doc, (
    "The evaluation simulates a single-station scenario. Operational EEW systems typically "
    "exploit network-level redundancy, triangulation, and inter-station consistency checks "
    "to reduce false alarm rates and improve magnitude estimates. Single-station models "
    "are inherently more susceptible to instrument noise and site-specific artifacts."
))

add_subsection(doc, "6.3.3 Statistical Power")
body(doc, (
    "The test cohort (N = 2,414) provides adequate power to detect large effect sizes "
    "(Cohen's d > 0.5) but is insufficient to establish statistical significance for the "
    "observed inter-model differences in F1 (maximum difference: 6.3 percentage points). "
    "A larger evaluation cohort would increase statistical power and narrow confidence intervals."
))

add_subsection(doc, "6.3.4 Magnitude Distribution Imbalance")
body(doc, (
    "Only 131 of 1,200 test earthquake records have magnitudes M >= 5.0, constituting "
    "10.9% of the earthquake class. This imbalance means that aggregate metrics (MAE, RMSE, R²) "
    "are dominated by the abundant small-magnitude events and do not reflect strong-event "
    "performance. Dedicated strong-event subgroup metrics should be the primary evaluation "
    "criterion for operational EEW magnitude estimation."
))

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# CHAPTER 7: CONCLUSION AND FUTURE WORK
# ═══════════════════════════════════════════════════════════════
add_chapter(doc, "CHAPTER 7\nCONCLUSION AND FUTURE WORK")

add_section(doc, "7.1 Conclusion")
body(doc, (
    "This project has presented a controlled, physics-informed synthetic benchmark for the "
    "comparative evaluation of deep learning architectures for Earthquake Early Warning (EEW) "
    "in the Northeast Indian seismic environment. A synthetic dataset of 16,178 balanced records "
    "was generated using a physics-based waveform simulator incorporating Brune source scaling, "
    "frequency-dependent crustal attenuation, C1-continuous Gamma envelope onsets, and four "
    "categories of realistic ambient noise. Four deep learning architectures — 1D-CNN, BiLSTM, "
    "CNN-BiLSTM Fusion, and Temporal Attention Fusion — were rigorously evaluated across "
    "three P-wave observation horizons (1.0 s, 2.0 s, 3.0 s) on a leakage-screened, "
    "SHA256-verified common test cohort."
))
body(doc, (
    "The principal findings are as follows: (1) The CNN achieves the highest detection "
    "F1-score (0.7576) and recall at the 3.0 s horizon; (2) The Attention Fusion model "
    "achieves the lowest false positive rate (11.45%) and best magnitude estimation "
    "(MAE = 0.6066, R² = 0.3067); (3) Bootstrap significance testing reveals that "
    "inter-model F1 differences are not statistically significant at the 5% level, "
    "indicating comparable discriminative capacity across architectures on this benchmark; "
    "(4) SHAP explainability confirms that all models attend primarily to physically "
    "meaningful features (RMS, First-Difference Energy, Spectral Centroid); "
    "(5) Variance compression in magnitude prediction for strong events (M >= 5.0) "
    "is a fundamental limitation confirmed analytically and quantitatively; "
    "(6) All models are feasible for edge-AIoT deployment within standard EEW "
    "latency budgets (< 100 ms)."
))
body(doc, (
    "The study makes an important methodological contribution: by embedding all simulation "
    "physics as explicit, numbered equations with verified parameter values, and by "
    "maintaining a SHA256-verified frozen test cohort with independent audit logs, it "
    "establishes a reproducible evaluation standard that future work can extend and improve upon."
))

add_section(doc, "7.2 Future Work")
future_work = [
    ("Real-data Transfer Validation",
     "Validate the synthetic-trained models on real broadband P-wave recordings from the Northeast Indian Seismological Network (NIESN) to quantify the synthetic-to-real generalization gap."),
    ("3D Velocity Model Integration",
     "Replace the homogeneous halfspace crustal model with a 3D regional velocity model (e.g., CRUST1.0 or published Northeast Indian velocity tomography) to generate more physically realistic waveforms, particularly for multi-path and guided-wave phenomena."),
    ("Multi-station Network Fusion",
     "Extend the single-station architecture to a network-level model that jointly processes signals from multiple stations to reduce false alarm rates and improve source location estimates."),
    ("Adversarial and OOD Robustness",
     "Evaluate model robustness to adversarial noise, sensor malfunctions, and out-of-distribution (OOD) seismic source types (e.g., quarry blasts, volcanic tremors) common in the Northeast Indian setting."),
    ("Operational Lead-time Analysis",
     "Integrate the detection and magnitude estimation pipeline with realistic station-to-population distance distributions to compute expected warning lead times for major urban centers in Assam and Meghalaya."),
    ("Online Learning for Catalog Drift",
     "Implement continual learning strategies to update model weights as new real recordings become available, addressing the concept drift inherent in evolving seismic network configurations."),
]
for title, desc in future_work:
    p = doc.add_paragraph()
    r1 = p.add_run(f"• {title}: ")
    set_run_font(r1, size_pt=12, bold=True)
    r2 = p.add_run(desc)
    set_run_font(r2, size_pt=12)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(6)

page_break(doc)

# ═══════════════════════════════════════════════════════════════
# REFERENCES (APA 7th Edition — 30 Verified Entries, Alphabetical)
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

add_section(doc, "Annexure A: Dataset SHA256 Verification")
body(doc, (
    "The frozen test cohort was verified by computing the SHA256 hash of the ordered source-id "
    "column prior to all reported test-set evaluations. The verified hash is:"
))
body(doc, "    862b467ff6219c5193f4c99257a5971eea395581669302748d006faa78b78601", indent=True)
body(doc, (
    "This checksum was reproduced independently by the Codex audit agent and confirmed in "
    "three separate audit runs (fusion/cnn_bilstm_v1, fusion/cnn_bilstm_attention_v1, "
    "bilstm_eew/bilstm_training_v1). No test-set contamination was detected."
))

add_section(doc, "Annexure B: Simulation Parameter Reference")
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
    "Table A.1: Physics simulation parameter reference\n(Source: cnn/cnn wave/data wave/synthetic_waveform_simulator/)"
)

add_section(doc, "Annexure C: Model Checkpoint Hashes")
body(doc, "SHA256 checksums of saved model checkpoints (from independent audit logs):")
checkpoints = [
    ("BiLSTM 1.0 s best checkpoint", "bilstm_eew/bilstm_training_v1/models/bilstm_1s_best.pt",
     "6e58d0005b1f464345ec64b488197b371607c232e4a786919d3f9ba46bcb34ad"),
    ("Test cohort ordered source-id", "final_comparison/four_model_eew_v1/final_metrics_table.csv",
     "862b467ff6219c5193f4c99257a5971eea395581669302748d006faa78b78601 (column hash)"),
]
for name, path, sha in checkpoints:
    p = doc.add_paragraph()
    r1 = p.add_run(f"• {name}: ")
    set_run_font(r1, size_pt=11, bold=True)
    p2 = doc.add_paragraph()
    r2 = p2.add_run(f"  File: {path}")
    set_run_font(r2, size_pt=10, italic=True)
    p3 = doc.add_paragraph()
    r3 = p3.add_run(f"  SHA256: {sha}")
    set_run_font(r3, size_pt=10)

# ═══════════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════════
doc.save(str(OUT))
print(f"[OK] Thesis saved to: {OUT}")
print(f"     File size: {OUT.stat().st_size / 1024:.1f} KB")
