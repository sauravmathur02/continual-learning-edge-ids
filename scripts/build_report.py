"""Builds the Edge AI project report (docs/Edge_AI_Project_Report.docx).

The professor's front page is used as the base document, so its layout and logo
are kept unchanged. All numbers in the text come from experiments/reports/ and
from the Edge Impulse runs recorded in docs/edge_impulse_path_a.md.

Usage:
    .venv\\Scripts\\python.exe scripts/build_report.py
"""

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FRONT_PAGE = Path.home() / "Downloads" / "edge ai front page.docx"
OUT = ROOT / "docs" / "Edge_AI_Project_Report.docx"

FONT = "Times New Roman"
TITLE = ("Continual Learning System for Adaptive Edge Intrusion Detection "
         "Mitigating Catastrophic Forgetting")


# --------------------------------------------------------------------------- helpers
def set_run_font(run, size=12, bold=None, italic=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), FONT)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, before=0, after=6, spacing=1.15, first_indent=None):
    pf = p.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = spacing
    if first_indent is not None:
        pf.first_line_indent = first_indent
    return p


class Report:
    def __init__(self, doc):
        self.doc = doc
        self.table_no = {}
        self.fig_no = {}
        self.chapter = 0

    # text -------------------------------------------------------------
    def _runs(self, p, text, size=12, italic=False):
        """Supports **bold** spans inside a paragraph."""
        parts = text.split("**")
        for i, part in enumerate(parts):
            if part:
                set_run_font(p.add_run(part), size=size, bold=(i % 2 == 1), italic=italic)

    def para(self, text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic=False, after=6):
        p = fmt(self.doc.add_paragraph(), align=align, after=after)
        self._runs(p, text, italic=italic)
        return p

    def bullets(self, items, numbered=False):
        for i, item in enumerate(items, 1):
            p = fmt(self.doc.add_paragraph(), after=3)
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.6)
            marker = f"{i}." if numbered else "\u2022"
            set_run_font(p.add_run(marker + "\t"))
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
            self._runs(p, item)

    def equation(self, text, label=None):
        p = fmt(self.doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=8, spacing=1.15)
        set_run_font(p.add_run(text), italic=True)
        if label:
            set_run_font(p.add_run(f"        ({label})"))

    # headings ---------------------------------------------------------
    def chapter_heading(self, title, numbered=True):
        p = self.doc.add_paragraph()
        p.paragraph_format.page_break_before = True
        if numbered:
            self.chapter += 1
            text = f"{self.chapter}. {title}"
        else:
            text = title
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=0, after=12, spacing=1.15)
        p.style = self.doc.styles["Heading 1"]
        set_run_font(p.add_run(text.upper()), size=16, bold=True)
        self.sub = 0
        return p

    def section(self, title):
        self.sub += 1
        self.subsub = 0
        p = self.doc.add_paragraph()
        p.style = self.doc.styles["Heading 2"]
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=12, after=6, spacing=1.15)
        p.paragraph_format.keep_with_next = True
        set_run_font(p.add_run(f"{self.chapter}.{self.sub} {title}"), size=13, bold=True)

    def subsection(self, title):
        self.subsub += 1
        p = self.doc.add_paragraph()
        p.style = self.doc.styles["Heading 3"]
        fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT, before=8, after=4, spacing=1.15)
        p.paragraph_format.keep_with_next = True
        set_run_font(p.add_run(f"{self.chapter}.{self.sub}.{self.subsub} {title}"), size=12, bold=True)

    # tables -----------------------------------------------------------
    def table(self, caption, header, rows, widths=None, font_size=10):
        n = self.table_no.get(self.chapter, 0) + 1
        self.table_no[self.chapter] = n
        cap = fmt(self.doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=4, spacing=1.0)
        cap.paragraph_format.keep_with_next = True
        set_run_font(cap.add_run(f"Table {self.chapter}.{n}: "), size=11, bold=True)
        set_run_font(cap.add_run(caption), size=11)

        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _borders(t)
        for r_i, row in enumerate([header] + rows):
            for c_i, val in enumerate(row):
                cell = t.rows[r_i].cells[c_i]
                cell.text = ""
                p = cell.paragraphs[0]
                fmt(p, align=WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER,
                    after=0, spacing=1.0)
                set_run_font(p.add_run(str(val)), size=font_size, bold=(r_i == 0))
                if r_i == 0:
                    _shade(cell, "D9D9D9")
            if r_i == 0:
                _repeat_header(t.rows[0])
        if widths:
            for row in t.rows:
                for c_i, w in enumerate(widths):
                    row.cells[c_i].width = Cm(w)
        fmt(self.doc.add_paragraph(), after=4, spacing=1.0)
        return f"Table {self.chapter}.{n}"

    def figure_placeholder(self, caption, what):
        n = self.fig_no.get(self.chapter, 0) + 1
        self.fig_no[self.chapter] = n
        t = self.doc.add_table(rows=1, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        _borders(t, dashed=True)
        cell = t.rows[0].cells[0]
        cell.width = Cm(14)
        p = fmt(cell.paragraphs[0], align=WD_ALIGN_PARAGRAPH.CENTER, before=26, after=26, spacing=1.0)
        set_run_font(p.add_run(f"[Insert screenshot: {what}]"), size=10, italic=True)
        cap = fmt(self.doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=10, spacing=1.0)
        set_run_font(cap.add_run(f"Figure {self.chapter}.{n}: "), size=11, bold=True)
        set_run_font(cap.add_run(caption), size=11)


def _borders(table, dashed=False):
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "dashed" if dashed else "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "808080" if dashed else "000000")
        borders.append(el)
    tbl_pr.append(borders)


def _shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def _repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    tr_pr.append(el)


def add_field(paragraph, instr, placeholder=""):
    run = paragraph.add_run()
    set_run_font(run, size=11)
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = instr
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = placeholder
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    for el in (b, i, s, t, e):
        run._r.append(el)


def style_headings(doc):
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)):
        try:
            st = doc.styles[name]
        except KeyError:
            from docx.enum.style import WD_STYLE_TYPE
            st = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            level = int(name[-1])
            ppr = st.element.get_or_add_pPr()
            ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), str(level - 1)); ppr.append(ol)
        st.font.name = FONT
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(12)


# --------------------------------------------------------------------------- content
def build():
    doc = Document(str(FRONT_PAGE))
    style_headings(doc)

    # New section for the body: normal margins and page numbers (front page stays unnumbered).
    body = doc.add_section(WD_SECTION.NEW_PAGE)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(body, side, Cm(2.54))
    body.left_margin = Cm(3.0)
    body.footer.is_linked_to_previous = False
    body.header.is_linked_to_previous = False
    fp = body.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_field(fp, "PAGE", "1")
    hp = body.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(hp.add_run("Edge AI Analytics (MMDM25B305) | Project Report"), size=9, italic=True)
    pg = OxmlElement("w:pgNumType"); pg.set(qn("w:start"), "1")
    body._sectPr.append(pg)

    r = Report(doc)

    # ---------------------------------------------------------------- Title of Project
    p = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, before=0, after=18, spacing=1.15)
    p.style = doc.styles["Heading 1"]
    set_run_font(p.add_run("TITLE OF PROJECT"), size=16, bold=True)
    p = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=18, spacing=1.3)
    set_run_font(p.add_run(TITLE), size=18, bold=True)

    for line in ("Minor Subject: Edge AI Analytics (MMDM25B305)",
                 "Semester III, Session 2026–27",
                 "School of Information Technology, Artificial Intelligence & Cyber Security (SITAICS)",
                 "Rashtriya Raksha University, Gandhinagar"):
        q = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.CENTER, after=2, spacing=1.15)
        set_run_font(q.add_run(line), size=12)

    q = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.LEFT, before=24, after=6, spacing=1.15)
    set_run_font(q.add_run("Abstract"), size=13, bold=True)
    r.para(
        "Intrusion detection models that run on edge devices such as routers and IoT gateways have to "
        "learn new attack types after they are deployed. A neural network that is simply fine-tuned on "
        "each new attack tends to lose what it learned earlier, a problem known as catastrophic forgetting. "
        "This project builds a class-incremental intrusion detection system on the CIC-IDS2017 dataset "
        "and measures how much of that forgetting Elastic Weight Consolidation (EWC) can prevent. The "
        "benchmark contains 1,629,225 labelled network flows from six classes, presented to the model as "
        "three tasks: DoS Hulk, then PortScan and DDoS, then FTP-Patator and SSH-Patator, with benign "
        "traffic present in every task. A 20,838-parameter multilayer perceptron was trained with plain "
        "sequential fine-tuning (Model A) and with EWC (Model B, λ = 5000, chosen on validation data) "
        "over three random seeds, using a leakage-controlled 70/15/15 split.")
    r.para(
        "With the destination port included as a feature, EWC raised global six-class accuracy from "
        "66.41% to 68.98% (paired t-test p = 0.019), lowered average forgetting from 19.92% to 17.94% and "
        "raised macro-F1 from 0.248 to 0.294. Without the port feature the differences were small and not "
        "statistically significant. Neither model kept DoS Hulk after the third task, while EWC kept part "
        "of DDoS and PortScan detection. EWC therefore reduces forgetting but does not remove it. The "
        "trained model was served through a FastAPI inference service with a web dashboard. For the "
        "Edge AI deployment, an Edge Impulse impulse (Raw Data block and Keras classifier) trained on all "
        "six classes together reached 87.74% test accuracy and a weighted F1 of 0.94. The float32 model "
        "was estimated at 1 ms latency, 2.2 KB RAM and 90.3 KB flash on a Nordic nRF5340 DK, and the EON "
        "compiled C++ library ran on Linux at 26–80 µs per flow. The int8 version failed (30.5% accuracy) "
        "because the scaled flow features are unbounded, which is reported as a practical finding.")

    # ---------------------------------------------------------------- Contents
    p = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.LEFT, after=12, spacing=1.15)
    p.paragraph_format.page_break_before = True
    set_run_font(p.add_run("CONTENTS"), size=16, bold=True)
    tp = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.LEFT, spacing=1.3)
    add_field(tp, 'TOC \\o "1-2" \\h \\z \\u',
              "Right-click here and choose Update Field to build the table of contents.")

    # ================================================================ 1. INTRODUCTION
    r.chapter_heading("Introduction")
    r.section("Background")
    r.para(
        "A network intrusion detection system (IDS) watches traffic and raises an alert when a flow looks "
        "like an attack. Signature-based systems such as Snort match traffic against rules written for "
        "known attacks, so they miss anything that has no rule yet. Machine learning based detectors learn "
        "the statistical shape of benign and malicious traffic from labelled examples and can generalise "
        "to variants of an attack, which is why they have been studied widely for intrusion detection [12].")
    r.para(
        "More of this detection is moving to the edge of the network. Home routers, industrial gateways "
        "and IoT hubs sit directly in front of the devices they protect, and inspecting traffic there "
        "avoids sending every flow to a central server. It cuts response time, saves uplink bandwidth and "
        "keeps raw traffic on site, which matters for privacy. The cost is that edge hardware is small. A "
        "typical microcontroller class device has a few hundred kilobytes of RAM and around a megabyte of "
        "flash, so the detection model has to be compact, and the device cannot keep a large archive of "
        "past traffic for retraining.")
    r.section("The Problem of Catastrophic Forgetting")
    r.para(
        "Attack traffic changes over time. New tools and techniques appear, and a detector trained once "
        "will slowly fall behind. The obvious fix is to update the model whenever labelled examples of a "
        "new attack become available. When a neural network is trained only on the new data, however, "
        "gradient descent moves the weights to fit the new task and overwrites the weights that encoded "
        "the earlier ones. Accuracy on old attacks drops sharply, sometimes to zero. This effect was first "
        "described by McCloskey and Cohen [3] and is called catastrophic forgetting [4].")
    r.para(
        "Retraining from scratch on all historical data avoids the problem, but on an edge device that "
        "data is usually not available. Storage is limited, and keeping raw traffic may not be allowed. "
        "Continual learning methods aim to learn a sequence of tasks while keeping performance on earlier "
        "tasks, without access to all past data [5]. This project studies one of the best known of these "
        "methods, Elastic Weight Consolidation (EWC) [1], for intrusion detection.")
    r.section("Motivation")
    r.para(
        "Most published IDS results train and test a model on one fixed dataset. That setting hides the "
        "forgetting problem entirely, because the model sees every attack class at once. We wanted to "
        "measure what happens in the more realistic case where attack classes arrive one group at a time, "
        "and to check whether a regularisation method that needs no stored traffic can keep earlier "
        "attacks detectable. A second motivation came from the course. The Edge AI subject uses the Edge "
        "Impulse platform [15], and we wanted to take an intrusion detection model through the same "
        "data, impulse, training, testing and deployment steps that the course guide [20] describes for "
        "industrial sensor data.")
    r.section("Objectives")
    r.bullets([
        "Build a class-incremental intrusion detection benchmark from the CIC-IDS2017 dataset with three "
        "sequential tasks and a fixed six-class output space.",
        "Prevent data leakage between training, validation and test data, including leakage through "
        "identical flow records and through the feature scaler.",
        "Train a compact neural network with naive sequential fine-tuning and with EWC, and compare them "
        "using accuracy, forgetting, backward transfer, macro-F1 and per-class recall over three seeds.",
        "Measure the effect of the destination port feature on both models.",
        "Serve the trained model through an inference API and a dashboard suitable for demonstration.",
        "Build, test and deploy an Edge Impulse impulse on the same data, obtain on-device estimates for "
        "a microcontroller target, and run the exported C++ library locally.",
    ], numbered=True)
    r.section("Scope and Limitations")
    r.para(
        "All experiments use recorded traffic from CIC-IDS2017. The system classifies flow records that "
        "have already been produced by the CICFlowMeter tool [14]; it does not capture packets from a live "
        "interface. Learning happens offline: the three tasks are trained in sequence in a script, and "
        "the deployed models are fixed checkpoints. The Edge Impulse model is trained on all six classes "
        "together because the platform retrains on the full project dataset, so it serves as a reference "
        "for what joint training achieves and is not itself a continual learner. These limits are "
        "discussed again in the conclusion.")

    # ================================================================ 2. KEYWORDS
    r.chapter_heading("Keywords")
    r.para(
        "**Keywords:** Edge AI, Intrusion Detection System, Continual Learning, Catastrophic Forgetting, "
        "Elastic Weight Consolidation, Class-Incremental Learning, CIC-IDS2017, Network Flow "
        "Classification, Multilayer Perceptron, TinyML, Edge Impulse, EON Compiler, Model Quantization.")
    r.para(
        "Edge Impulse [15] builds on the TinyML inference stack of TensorFlow Lite Micro [16], and its "
        "EON Compiler is used for the deployment described in Section 4.")
    r.para("The terms are used in this report with the following meanings.")
    terms = [
        ("Edge AI", "Running machine learning inference on or near the device that produces the data, "
                    "instead of in a remote data centre."),

        ("Network flow", "A summary of one bidirectional connection described by statistics such as "
                         "duration, packet counts, byte rates and inter-arrival times."),
        ("Continual learning", "Learning from a sequence of tasks, one after another, while keeping "
                               "performance on the earlier tasks [5]."),
        ("Catastrophic forgetting", "The sharp loss of accuracy on earlier tasks when a network is "
                                    "trained on a new one [3], [4]."),
        ("Class-incremental learning", "A continual learning setting where new classes appear in each "
                                       "task and, at test time, the model must choose among all classes "
                                       "seen so far without being told which task a sample belongs to [6]."),
        ("Elastic Weight Consolidation (EWC)", "A regularisation method that slows down changes to weights "
                                               "that were important for earlier tasks, measured by the "
                                               "Fisher information [1]."),

        ("Backward transfer (BWT)", "The average change in accuracy on earlier tasks after learning the "
                                    "later ones. Negative values indicate forgetting [9]."),
        ("Impulse", "Edge Impulse's name for a full pipeline of input block, processing block and "
                    "learning block [20]."),
        ("EON Compiler", "Edge Impulse's compiler that turns a trained model into plain C++ source code "
                         "to reduce RAM and flash use on the target device [21]."),
        ("Quantization (int8)", "Storing weights and activations as 8-bit integers instead of 32-bit "
                                "floats to reduce memory and speed up inference."),
    ]
    r.table("Definitions of the main terms", ["Term", "Meaning in this report"],
            [[a, b] for a, b in terms], widths=[4.5, 11.0], font_size=10)

    # ================================================================ 3. METHODOLOGY
    r.chapter_heading("Methodology")
    r.para(
        "This section describes how the benchmark was constructed, how the model was trained under the "
        "two strategies, how results were measured, and how the Edge Impulse workflow from the course "
        "guide was applied to network flow data.")

    r.section("Problem Formulation")
    r.para(
        "Let x be a vector of flow features and y one of six classes: BENIGN, DoS Hulk, PortScan, DDoS, "
        "FTP-Patator and SSH-Patator. The model is trained on tasks T1, T2 and T3 in that order. While "
        "training on task Tk the learner only has the training data of Tk. It has no stored samples from "
        "earlier tasks. After each task the model is evaluated on the held-out test data of every task.")
    r.para(
        "We use the class-incremental setting [6]. The network always has six outputs, and the predicted "
        "class is the argmax over all six logits. No task identifier is given at test time and no output "
        "is masked. This matches deployment, where a router receives a flow with no label and no hint of "
        "which attack family it might belong to. It is also the hardest of the three standard continual "
        "learning settings, and the one in which regularisation methods such as EWC are known to struggle [6].")

    r.section("Dataset")
    r.para(
        "CIC-IDS2017 [2] was produced by the Canadian Institute for Cybersecurity. It records five days "
        "of traffic from a testbed with realistic benign user behaviour and scheduled attacks, converted "
        "to flow records by CICFlowMeter. We used the MachineLearningCSV release. Four of its eight daily "
        "files contain the classes chosen for the benchmark. Rows with other labels in those files (for "
        "example DoS Slowloris or Heartbleed in the Wednesday file) were left out, so the benchmark pool "
        "contains 1,629,225 flows.")
    r.table("CIC-IDS2017 files used and the task each one feeds",
            ["Source file", "Classes used", "Task"],
            [["Wednesday-workingHours.pcap_ISCX.csv", "BENIGN, DoS Hulk", "Task 1"],
             ["Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv", "BENIGN, PortScan", "Task 2"],
             ["Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv", "BENIGN, DDoS", "Task 2"],
             ["Tuesday-WorkingHours.pcap_ISCX.csv", "BENIGN, FTP-Patator, SSH-Patator", "Task 3"]],
            widths=[8.0, 5.0, 2.5])
    r.para(
        "The class balance is very uneven. Benign traffic makes up 67.4% of the pool, while FTP-Patator "
        "and SSH-Patator together are under 1%. Table 3.2 gives the counts and how they were split. "
        "Earlier studies have documented labelling and feature extraction problems in CIC-IDS2017 [13]; "
        "we did not relabel the data, but we checked for records whose features are identical yet carry "
        "different labels and found 86 such patterns covering 5,839 flows.")
    r.table("Class counts in the benchmark pool and in the global split (76-feature setting)",
            ["Class", "Pool", "Train", "Validation", "Test"],
            [["BENIGN", "1,097,360", "765,515", "164,720", "167,125"],
             ["DoS Hulk", "231,073", "157,564", "33,284", "40,225"],
             ["PortScan", "158,930", "109,117", "29,870", "19,943"],
             ["DDoS", "128,027", "89,619", "19,206", "19,202"],
             ["FTP-Patator", "7,938", "5,743", "1,106", "1,089"],
             ["SSH-Patator", "5,897", "4,034", "1,026", "837"],
             ["Total", "1,629,225", "1,131,592", "249,212", "248,421"]],
            widths=[3.5, 3.0, 3.0, 3.0, 3.0])

    r.section("Data Cleaning and Leakage Control")
    r.para(
        "Leakage happens when information from the test data reaches the model during training, and it "
        "makes results look better than they are. Flow datasets are prone to it in three ways, and each "
        "was handled separately.")
    r.subsection("Identifier columns")
    r.para(
        "Columns that identify a specific host or session rather than describe behaviour were removed: "
        "Flow ID, Source IP, Source Port, Destination IP, Timestamp and External IP. In the testbed the "
        "attacker used fixed addresses, so a model could learn to recognise the attacker's IP instead of "
        "the attack. The column Fwd Header Length.1 is an exact copy of Fwd Header Length and was also "
        "dropped. Destination Port was treated as a separate experimental factor (Section 3.9). Removing "
        "it leaves 76 features; keeping it gives 77.")
    r.subsection("Duplicate flows across splits")
    r.para(
        "CIC-IDS2017 contains many flows whose feature vectors are exactly identical, especially in the "
        "DoS and PortScan traffic. If one copy lands in training and another in the test set, the test "
        "measures memory rather than generalisation. We did not delete these repeats, because they are "
        "real observations, but we kept every copy of a feature vector in the same split. Each row was "
        "hashed on its 76 feature values, which grouped the pool into 887,095 unique groups. The groups, "
        "not the rows, were shuffled and split 70/15/15 within each class using seed 42. Records with "
        "conflicting labels were grouped under their attack label so that they also stay together. A "
        "check after the split confirmed that no hash appears in more than one partition.")
    r.subsection("Scaler fitted on Task 1 only")
    r.para(
        "Missing values and the infinite values that CICFlowMeter writes for some rate features were "
        "replaced with the median of each feature, and the features were then scaled with a RobustScaler, "
        "which subtracts the median and divides by the interquartile range. Both the medians and the "
        "scaler were fitted on Task 1 training data only and then frozen. Fitting them on all data would "
        "leak test statistics, and refitting them for each task would change the input space under the "
        "model and add a source of forgetting that has nothing to do with the method being tested.")

    r.section("Task Construction")
    r.para(
        "The global training partition was divided into three tasks by attack family. Benign traffic is "
        "needed in every task, otherwise the model would learn that every flow in Task 2 is an attack. "
        "The benign training pool was divided into three disjoint slices, one per task, so that no benign "
        "flow is trained on twice. Benign groups whose feature vectors also occur with an attack label "
        "were routed to the slice of the task containing that attack. Validation and test sets for each "
        "task contain all global validation or test rows of the classes in that task.")
    r.table("Composition of the three sequential training tasks",
            ["Task", "Classes", "Training flows", "Class shares in training data"],
            [["Task 1", "BENIGN, DoS Hulk", "463,024", "BENIGN 66.0%, DoS Hulk 34.0%"],
             ["Task 2", "BENIGN, PortScan, DDoS", "433,419", "BENIGN 54.2%, PortScan 25.2%, DDoS 20.7%"],
             ["Task 3", "BENIGN, FTP-Patator, SSH-Patator", "235,149",
              "BENIGN 95.8%, FTP-Patator 2.4%, SSH-Patator 1.7%"]],
            widths=[1.8, 4.5, 2.6, 6.6])
    r.para(
        "Task 3 is heavily imbalanced. To stop the model from predicting benign for everything, the loss "
        "in each task used balanced class weights computed from that task's training data only, with "
        "weight zero for classes absent from the task. For Task 3 this gave weights of 0.35 for BENIGN, "
        "13.6 for FTP-Patator and 19.4 for SSH-Patator.")

    r.section("Model Architecture")
    r.para(
        "The classifier, IDSNet, is a multilayer perceptron. Flow features are already engineered "
        "statistics with no spatial or temporal order inside a record, so convolutional or recurrent "
        "layers would add cost without a clear benefit. The network has three hidden layers of 128, 64 "
        "and 32 units, each followed by layer normalisation [19], ReLU and dropout of 0.2, and a final "
        "linear layer with six outputs. Weights use Kaiming initialisation.")
    r.para(
        "Layer normalisation was chosen instead of batch normalisation on purpose. Batch normalisation "
        "keeps running averages of activations that are updated by every batch of every task. When the "
        "task changes, those statistics shift towards the new data and damage performance on old tasks "
        "even if the weights are protected. Layer normalisation computes statistics per sample and has no "
        "running state, so it adds no such drift.")
    r.table("Layers and parameter count of IDSNet (76 input features)",
            ["Layer", "Output size", "Parameters"],
            [["Input", "76", "0"],
             ["Linear + LayerNorm + ReLU + Dropout(0.2)", "128", "9,856 + 256"],
             ["Linear + LayerNorm + ReLU + Dropout(0.2)", "64", "8,256 + 128"],
             ["Linear + LayerNorm + ReLU + Dropout(0.2)", "32", "2,080 + 64"],
             ["Linear (logits)", "6", "198"],
             ["Total", "", "20,838"]],
            widths=[8.0, 3.0, 4.0])
    r.para(
        "The 77-feature variant has 21,094 parameters. At 32-bit precision either model needs about "
        "83 KB for its weights, which fits comfortably on the microcontrollers targeted in Section 4.")

    r.section("Training Strategies")
    r.subsection("Model A: naive sequential fine-tuning")
    r.para(
        "Model A is trained on Task 1, then on Task 2 starting from the Task 1 weights, then on Task 3. "
        "The loss is the class-weighted cross-entropy on the current task only. Nothing protects earlier "
        "knowledge, so Model A shows how much forgetting occurs without any countermeasure.")
    r.subsection("Model B: Elastic Weight Consolidation")
    r.para(
        "EWC [1] treats training as estimating which weights matter for each finished task. After task t, "
        "it stores a copy of the weights θ*t and an importance value Ft,i for every weight i. While training "
        "a later task k, it adds a quadratic penalty that pulls important weights back towards their old "
        "values:")
    r.equation("L(θ) = L_CE,k(θ) + Σ_{t<k} Σ_i (λ / 2) · F_t,i · (θ_i − θ*_t,i)²", "3.1")
    r.para(
        "Here L_CE,k is the class-weighted cross-entropy on task k, and λ sets how strongly old tasks are "
        "protected. The importance Ft,i is the diagonal of the empirical Fisher information, estimated as "
        "the mean squared gradient of the log-likelihood of the true label over a stratified sample of "
        "5,000 training flows from task t:")
    r.equation("F_t,i = (1 / N) Σ_n ( ∂ log p(y_n | x_n ; θ*_t) / ∂θ_i )²", "3.2")
    r.para(
        "A weight with a large Fisher value strongly affects the predictions on that task, so moving it "
        "is expensive. Weights with small values remain free to learn the new task. A separate penalty is "
        "kept for each finished task. The method stores only weights and Fisher values, about two copies "
        "of the model per task, and no traffic, which suits an edge device.")
    r.subsection("Shared training settings")
    r.table("Training settings used for both models",
            ["Setting", "Value"],
            [["Optimiser", "Adam [18], learning rate 0.003, weight decay 1e-4"],
             ["Batch size / epochs per task", "256 / 3"],
             ["Loss", "Cross-entropy with per-task balanced class weights"],
             ["EWC λ (Model B)", "5000, chosen on validation data (Section 3.7)"],
             ["Fisher sample size", "5,000 flows per task (3,000 during the λ search)"],
             ["Random seeds", "42, 123, 999"],
             ["Hardware", "CPU only (PyTorch 2.15, Python 3.11)"]],
            widths=[5.5, 10.0])

    r.section("Selection of the EWC Strength")
    r.para(
        "If λ is too small, EWC behaves like naive fine-tuning. If it is too large, the network cannot "
        "learn new tasks. λ was chosen from a logarithmic grid by running the full three-task sequence "
        "with two epochs per task and scoring each value on the validation sets only. The score was the "
        "average task accuracy minus half the forgetting, so that a value that simply refuses to learn new "
        "tasks is not rewarded. The test set was not used for this choice.")
    r.table("Validation results of the λ search (76 features, seed 42)",
            ["λ", "Avg. task accuracy", "Forgetting", "Global macro-F1", "Score"],
            [["10", "81.98%", "22.95%", "0.192", "0.705"],
             ["100", "80.79%", "23.24%", "0.177", "0.692"],
             ["500", "80.46%", "23.99%", "0.197", "0.685"],
             ["1,000", "80.67%", "22.01%", "0.294", "0.697"],
             ["2,500", "79.87%", "24.17%", "0.238", "0.678"],
             ["5,000", "84.32%", "16.95%", "0.378", "0.758"],
             ["10,000", "79.68%", "24.10%", "0.279", "0.676"]],
            widths=[2.5, 3.5, 3.0, 3.5, 2.5])
    r.para(
        "λ = 5000 gave the best score and was used for all test runs. The scores do not change smoothly "
        "with λ, and the search used a single seed, so the gap between 5000 and its neighbours is partly "
        "noise. We note this as a limitation rather than a strong result.")

    r.section("Evaluation Metrics")
    r.para(
        "After training on task i, the model is evaluated on the test set of every task j, giving an "
        "accuracy matrix R where R_i,j is the accuracy on task j after training up to task i. With T = 3 "
        "tasks, the following summary metrics are used [9], [11]:")
    r.equation("A_T = (1 / T) Σ_j R_T,j", "3.3")
    r.equation("F = (1 / (T − 1)) Σ_{j<T} ( max_{l<T} R_l,j − R_T,j )", "3.4")
    r.equation("BWT = (1 / (T − 1)) Σ_{j<T} ( R_T,j − R_j,j )", "3.5")
    r.para(
        "A_T is the average task accuracy at the end, F is the average drop from the best accuracy ever "
        "reached on each earlier task, and BWT is the average change on earlier tasks since they were "
        "learned. In this benchmark F equals −BWT because accuracy on a task never improved after it was "
        "learned.")
    r.para(
        "Task accuracy alone is misleading here. Every task test set is mostly benign traffic (between "
        "67% and 99%), so a model that has forgotten an attack completely can still score above 70% on "
        "that task by predicting benign. We therefore also report global accuracy and macro-F1 on the full "
        "six-class test set of 248,421 flows, and per-class recall, which shows directly whether an attack "
        "is still detected. Macro-F1 across seeds is reported as the mean of the per-seed values. Model A "
        "and Model B are compared with a paired t-test over the three seeds. With N = 3 (two degrees of "
        "freedom) these tests have little power, so p-values are treated as indicative only.")

    r.section("Destination Port Ablation")
    r.para(
        "Destination port is a strong signal for some attacks. PortScan probes many ports and the "
        "Patator attacks target ports 21 and 22. It is also easy for an attacker to change and can tie a "
        "model to one network's services. We therefore ran every experiment twice, with 76 features "
        "(port removed) and with 77 features (port kept). To make the comparison fair, both settings use "
        "exactly the same partition: the groups were formed on the 76 features, and the port column was "
        "added back after the split. Both settings are evaluated on the same 248,421 test flows. A "
        "separate scaler was fitted on Task 1 training data for the 77-feature setting.")

    r.section("Edge Impulse Workflow")
    r.para(
        "The course guide [20] builds an impulse for AC motor fault detection: raw current signals are "
        "imported, Spectral Analysis and Flatten blocks extract frequency and statistical features, a "
        "LightGBM learning block classifies them, and the result is deployed as a C++ library built with "
        "the EON compiler. We followed the same sequence of steps and adapted the blocks to tabular "
        "flow data.")
    r.table("Mapping of the course guide steps to this project",
            ["Guide step", "Guide example", "This project"],
            [["Data ingestion", "Transformation block converts .txt signals to JSON",
              "Python export script writes scaled flows to CSV; CSV Wizard imports them as tabular samples"],
             ["Processing block", "Spectral Analysis and Flatten",
              "Raw Data block, because each flow is already 76 engineered statistics"],
             ["Learning block", "LightGBM random forest",
              "Keras classifier; classical ML blocks require the Enterprise plan"],
             ["Feature exploration", "3D Feature Explorer (UMAP)", "Same"],
             ["Testing", "Hold-out test set", "Held-out flows from the project's own test partition"],
             ["Target estimation", "Nordic nRF5340 DK", "Nordic nRF5340 DK (Cortex-M33, 128 MHz)"],
             ["Deployment", "C++ library with EON, tested with example-standalone-inferencing-linux",
              "Same"]],
            widths=[3.2, 5.6, 6.7], font_size=9.5)
    r.para(
        "Spectral Analysis and Flatten compute features over a time window of a raw signal. A CIC-IDS2017 "
        "row is not a window of samples. It is a single record whose 76 values are already summary "
        "statistics computed by CICFlowMeter over the life of the flow, so a frequency transform across "
        "its columns would have no physical meaning. The Raw Data block passes the features through "
        "unchanged, which is what Edge Impulse recommends for pre-processed tabular data [21]. The "
        "LightGBM block named in the guide is part of Edge Impulse's classical ML support, which is only "
        "available on the Enterprise plan. The free Developer plan used here offers Classification, "
        "Regression and anomaly detection blocks, so the Keras Classification block was used.")
    r.para(
        "Edge Impulse retrains on the whole project dataset, so its model learns all six classes jointly. "
        "We use it as the deployment path for the edge device and as a joint-training reference, against "
        "which the forgetting of the sequential models can be judged.")

    # ================================================================ 4. IMPLEMENTATION
    r.chapter_heading("Implementation")
    r.para(
        "This section describes the software that implements the methodology, presents the experimental "
        "results, and documents the deployment through the inference service, the dashboard and Edge "
        "Impulse.")

    r.section("Tools and Environment")
    r.table("Software used",
            ["Component", "Tool"],
            [["Language and runtime", "Python 3.11.9 in a virtual environment"],
             ["Deep learning", "PyTorch 2.15 (CPU) [17]"],
             ["Data handling and preprocessing", "pandas, NumPy, scikit-learn [23]"],
             ["Statistics", "SciPy (paired t-test)"],
             ["Inference service", "FastAPI with Uvicorn, Pydantic schemas"],
             ["Dashboard", "React 19, TypeScript, Vite, Tailwind CSS, Recharts"],
             ["Containerisation", "Docker and docker-compose"],
             ["Testing", "pytest, 73 tests (data pipeline, partition checks, EWC, inference engine, API)"],
             ["Edge deployment", "Edge Impulse Studio (Developer plan), EON Compiler, "
                                 "example-standalone-inferencing-linux under WSL2 Ubuntu"]],
            widths=[5.5, 10.0])

    r.section("Code Organisation")
    r.para(
        "The code is split into modules that can be tested separately. src/data holds the class schema, "
        "the preprocessor and the task manager that builds the partition and the task splits. "
        "src/models holds IDSNet, and src/continual holds the shared trainer, the EWC penalty and the "
        "metrics. The experiments are run by scripts/run_phase3_experiments.py (the λ search and the "
        "76-feature runs) and scripts/run_shared_port_ablation.py (the 77-feature runs). src/edge contains "
        "the inference engine and the FastAPI service, frontend/ the dashboard, and two scripts export the "
        "Edge Impulse data and test the exported C++ library.")

    r.section("Data Pipeline and Training Code")
    r.para(
        "The four CSV files are read with pandas and concatenated. Column names are stripped of the "
        "leading spaces present in the original files, labels are mapped to the six canonical class names, and rows outside the six benchmark classes are dropped. The "
        "cleaning step removes identifier columns and converts infinite values to missing values without "
        "dropping rows.")
    r.para(
        "Row hashes are computed with pandas' hash_pandas_object over the sorted feature columns, which is "
        "deterministic across runs. The task manager then assigns groups to partitions, slices the benign "
        "pool, builds the three task training sets and asserts that no hash is shared between train, "
        "validation and test, and that no benign hash is shared between tasks. The run stops with an "
        "error if any of these checks fails. The fitted preprocessors are saved with joblib together with "
        "a JSON file listing feature order, medians and scaler parameters, so the inference service "
        "applies exactly the transformation used in training.")

    r.para(
        "Both strategies share one trainer class. The only difference is that the EWC learner adds the "
        "penalty of Equation 3.1 to the loss and, at the end of each task, computes the Fisher diagonal "
        "and stores a copy of the weights. Fisher values are computed with per-sample gradients in "
        "batches of 64 flows drawn in proportion to the class shares of the task. After each task the "
        "trainer evaluates the model on all three task test sets and the global test set, fills one row "
        "of the accuracy matrix, and saves a checkpoint. Each run writes its checkpoints into a folder "
        "named by setting, model and seed, and a registry file records the path, size, parameter count "
        "and SHA-256 hash of the twelve final checkpoints (two settings, two models, three seeds).")

    r.section("Continual Learning Results")
    r.subsection("Overall comparison")
    r.para("Table 4.2 summarises the final results after Task 3, as mean and standard deviation over "
           "three seeds, on the same 248,421 test flows.")
    r.table("Results after Task 3 (mean ± standard deviation over three seeds)",
            ["Setting", "Model", "Avg. task acc.", "Forgetting", "Global acc.", "Macro-F1"],
            [["76 features", "A: Naive", "80.23 ± 0.74%", "24.04 ± 0.96%", "62.64 ± 0.57%", "0.199 ± 0.003"],
             ["76 features", "B: EWC", "79.29 ± 2.06%", "23.76 ± 2.21%", "63.43 ± 1.60%", "0.239 ± 0.029"],
             ["77 features", "A: Naive", "85.10 ± 0.51%", "19.92 ± 0.57%", "66.41 ± 0.39%", "0.248 ± 0.017"],
             ["77 features", "B: EWC", "85.87 ± 0.09%", "17.94 ± 0.59%", "68.98 ± 0.52%", "0.294 ± 0.035"]],
            widths=[2.4, 2.2, 2.8, 2.8, 2.8, 2.6], font_size=9.5)
    r.para(
        "With 77 features, EWC improved on naive fine-tuning on every metric. The gain in global accuracy "
        "(+2.57 points) was consistent across seeds and reached p = 0.019. Forgetting fell in all three "
        "seeds (by 2.40, 0.95 and 2.61 points), with p = 0.062. The macro-F1 gain of 0.046 was not "
        "significant (p = 0.233) because one seed went the other way. With 76 features, EWC improved "
        "macro-F1 by 0.040 (p = 0.161), while the forgetting and accuracy differences were within noise "
        "(p = 0.898 and p = 0.585).")
    r.subsection("Accuracy matrices")
    r.table("Mean accuracy matrix R (%) for the 76-feature setting; rows are the last task trained",
            ["Trained up to", "A: Task 1", "A: Task 2", "A: Task 3", "B: Task 1", "B: Task 2", "B: Task 3"],
            [["Task 1", "97.85", "–", "–", "97.25", "–", "–"],
             ["Task 2", "79.55", "98.88", "–", "80.69", "98.18", "–"],
             ["Task 3", "74.13", "74.51", "92.05", "72.44", "75.47", "89.98"]],
            widths=[2.8, 2.1, 2.1, 2.1, 2.1, 2.1, 2.1], font_size=9.5)
    r.para(
        "Both models learn each new task well, with over 97% accuracy on Task 1 and Task 2 when they are "
        "current. Training on Task 2 drops Task 1 accuracy by about 17 to 18 points in both models, and "
        "Task 3 removes another 5 to 8 points. EWC keeps slightly more of Task 1 after Task 2 and of Task 2 "
        "after Task 3, but learns Task 3 a little less well (89.98% against 92.05%). This is the expected "
        "trade-off of EWC between stability and plasticity.")
    r.subsection("Per-class recall")
    r.para(
        "Table 4.4 shows why task accuracy hides the real problem. The remaining 72 to 75% task accuracy "
        "on Tasks 1 and 2 comes almost entirely from benign flows.")
    r.table("Per-class recall on the global test set after Task 3 (mean confusion matrix over seeds)",
            ["Class", "A, 76 feat.", "B, 76 feat.", "A, 77 feat.", "B, 77 feat."],
            [["BENIGN", "92.0%", "89.9%", "97.6%", "97.1%"],
             ["DoS Hulk (Task 1)", "0.0%", "0.0%", "0.0%", "0.0%"],
             ["PortScan (Task 2)", "0.0%", "0.1%", "0.0%", "15.3%"],
             ["DDoS (Task 2)", "0.0%", "28.4%", "0.0%", "21.1%"],
             ["FTP-Patator (Task 3)", "99.3%", "99.3%", "99.4%", "99.4%"],
             ["SSH-Patator (Task 3)", "99.0%", "98.7%", "99.2%", "98.8%"]],
            widths=[4.3, 2.8, 2.8, 2.8, 2.8])
    r.para(
        "After Task 3 the naive model detects none of the earlier attacks. Every DoS Hulk and DDoS flow is "
        "classified as benign, and PortScan flows are labelled benign or SSH-Patator. EWC keeps a "
        "meaningful share of DDoS (28.4% without port, 5,451 flows on average) and, with the port "
        "feature, part of PortScan as well. DoS Hulk, learned first and protected for the longest time, is "
        "lost by both models. The macro-F1 advantage of EWC comes from these partially retained classes.")
    r.subsection("Effect of the destination port")
    r.para(
        "Adding the port helped both models. Forgetting fell by about 4 points for naive training and "
        "6 points for EWC, and EWC's macro-F1 rose from 0.239 to 0.294. The port mainly helps PortScan, "
        "whose flows target many different ports, and keeps benign traffic on common service ports "
        "separate from attacks. Because a port feature can make a model depend on one network's "
        "configuration, both settings are reported, and the 76-feature model is used as the default in the "
        "inference service.")

    r.section("Discussion of the Results")
    r.para(
        "The results support the claim that EWC mitigates catastrophic forgetting in this setting, and "
        "they do not support a claim that it prevents it. Three observations explain the size of the "
        "effect.")
    r.para(
        "First, the setting is class-incremental. When Task 3 is trained, the loss only contains BENIGN, "
        "FTP-Patator and SSH-Patator. The output weights for DoS Hulk, PortScan and DDoS receive gradients "
        "that push their logits down, because those classes never appear as targets. EWC penalises changes "
        "to important weights, but it does not stop the old classes' logits from losing against the newest "
        "classes. This recency bias is a known weakness of regularisation-only methods in class-incremental "
        "learning, where methods that replay a few stored samples usually do much better [6], [8].")
    r.para(
        "Second, the Fisher estimate is dominated by benign traffic, which is 54% to 96% of each task. The "
        "weights that matter most for separating benign flows are protected strongly, and the weights that "
        "separate the smaller attack classes less so. Third, EWC uses only the diagonal of the Fisher "
        "matrix and ignores interactions between weights, which is a coarse approximation for a network of "
        "this size [1].")
    r.para(
        "For an edge deployment the practical reading is this. EWC adds no stored traffic and only a small "
        "memory cost, and it turns complete loss of some earlier attacks into partial detection. On its own "
        "it is not enough to keep an IDS reliable across attack families, and a small replay memory would be "
        "the next step to test.")

    r.section("Inference Service and Dashboard")
    r.para(
        "The trained models are served by a FastAPI application. At start-up it loads the checkpoint "
        "registry, verifies the SHA-256 hash of the requested checkpoint before loading it, and loads the "
        "frozen preprocessor for the matching feature setting. Models are cached after the first load and "
        "access is guarded by a lock so that concurrent requests are safe. Inputs are validated: a request "
        "missing any of the expected feature columns is rejected with a clear error, uploaded CSV files "
        "are limited in size and row count, and duplicate columns are refused.")
    r.para(
        "The service exposes GET /health, /model/info, /checkpoints and /metrics for status and model "
        "metadata, POST /predict for a single flow, POST /predict/batch for an uploaded CSV file, and "
        "/ui for the dashboard.")
    r.para(
        "The dashboard is a React application served by the same process, so the demonstration needs a "
        "single command (start_demo.ps1). Its pages present the dataset, the research results and model "
        "comparison, the port ablation, model information and the experiment reports, using the result "
        "files produced by the experiments. The Attack Detection page sends sample flows or an uploaded "
        "CSV file to the API and shows the predicted class, the class probabilities and the latency for "
        "each flow, as measured by the service.")
    r.figure_placeholder("Attack Detection page classifying a sample flow",
                         "Attack Detection page with a prediction result")

    r.section("Edge Impulse Implementation")
    r.subsection("Data export and ingestion")
    r.para(
        "The script export_edge_impulse_csv.py rebuilds the same partition and frozen Task 1 scaler used "
        "in the experiments and writes scaled feature rows to CSV, with lowercase labels and column names "
        "that are safe in C++ code. Because the free plan limits job time, each task file was sampled to at "
        "most 4,000 flows per attack class and 2,000 benign flows, giving 26,000 training rows. The test "
        "file holds 5,500 flows drawn from the held-out test partition, so no flow appears in both. The "
        "script also writes one test flow per class as a plain text file for the C++ test, and the "
        "medians, centres and scales needed to preprocess raw flows on a device.")
    r.para(
        "In the CSV Wizard the data was declared as not time-series, with the label column set and the "
        "other 76 columns as features. The three task files were uploaded as training data and the test "
        "file as test data. Studio created 18,939 training samples from the 26,000 rows. PortScan was "
        "affected most, falling from 4,000 to about 350 samples. The most likely cause is that identical "
        "samples are skipped on upload, since many PortScan flows have identical features.")
    r.subsection("Impulse design and feature generation")
    r.para(
        "The impulse uses the 76 input features, a Raw Data processing block with no extra scaling (the "
        "data is already scaled), and a Classification learning block with six outputs. The "
        "processing block needs 304 bytes of RAM. In the Feature "
        "Explorer, DoS Hulk, DDoS and the Patator classes form clear clusters, while PortScan and part of "
        "the benign traffic overlap, which matches the per-class results below.")
    r.figure_placeholder("Impulse design with Raw Data and Classification blocks", "Create impulse page")
    r.figure_placeholder("Feature Explorer view of the generated features", "Feature explorer")
    r.subsection("Training")
    r.para(
        "The Keras classifier mirrors IDSNet with dense layers of 128, 64 and 32 units and dropout of 0.2. "
        "It was trained for 50 cycles with a learning rate of 0.001, a batch size of 64, a 20% validation "
        "split and automatic class balancing to compensate for the reduced PortScan count. The float32 "
        "model reached 94.0% validation accuracy, a loss of 0.20, a weighted F1 of 0.94 and an area under "
        "the ROC curve of 1.00. Per-class accuracy ranged from 91.4% for PortScan to 99.7% for FTP-Patator.")
    r.para(
        "The int8 quantised version reached only 30.5% validation accuracy and labelled every sample as "
        "benign. The cause is the input range. RobustScaler centres and scales the data but does not "
        "bound it, and a few flows have extreme byte and packet rates, so scaled values range from −2.7 "
        "to 7.4 × 10⁷ while 83% of values are smaller than 1. With one 8-bit scale for the input, the "
        "quantisation step is about 580,000, and 99.9% of the inputs round to zero. A signed logarithm "
        "applied before scaling would bring the values into a range int8 can represent; this is left for "
        "future work, and the float32 model was deployed.")
    r.subsection("Testing")
    r.para(
        "Model testing on the held-out flows gave 87.74% accuracy, a weighted F1 of 0.94, weighted "
        "precision and recall of 0.94 and an area under the ROC curve of 0.99. Accuracy is lower than F1 "
        "because Edge Impulse marks predictions with a top probability below 0.6 as uncertain and counts "
        "them as errors. About 10% of benign and DDoS samples and 9% of PortScan samples fell into this "
        "group, while confident wrong labels were rare.")
    r.table("Edge Impulse model testing results (float32)",
            ["Class", "F1 score"],
            [["BENIGN", "0.87"], ["DDoS", "0.94"], ["DoS Hulk", "0.95"], ["FTP-Patator", "0.99"],
             ["PortScan", "0.85"], ["SSH-Patator", "0.96"],
             ["Overall", "Accuracy 87.74%, weighted F1 0.94, AUC 0.99"]],
            widths=[5.0, 8.0])
    r.figure_placeholder("Model testing results on the held-out test data", "Model testing page")
    r.subsection("On-device estimates and deployment")
    r.para(
        "With the Nordic nRF5340 DK (Cortex-M33 at 128 MHz) selected as the target, Edge Impulse estimated "
        "the resources shown in Table 4.6. The model was built as a C++ library with the EON Compiler and "
        "float32 weights. The library contains the edge-impulse-sdk, the model parameters and the EON "
        "compiled model, takes 76 float inputs and returns six class scores.")
    r.table("Estimated resources on the Nordic nRF5340 DK",
            ["Version", "Latency", "Peak RAM", "Flash", "Accuracy"],
            [["Quantized (int8)", "1 ms", "1.7 KB", "34.7 KB", "30.5% (validation)"],
             ["Unoptimized (float32), deployed", "1 ms", "2.2 KB", "90.3 KB", "87.74% (test)"]],
            widths=[5.0, 2.2, 2.4, 2.4, 3.5])
    r.para(
        "The float32 model uses well under 1% of the board's 512 KB of RAM and under 10% of its 1 MB of "
        "flash, so the larger size compared with int8 has no practical cost on this target.")
    r.subsection("Local test of the C++ library")
    r.para(
        "Following the guide, the library was compiled with Edge Impulse's "
        "example-standalone-inferencing-linux project using APP_CUSTOM=1 make under WSL2 Ubuntu on an "
        "x86-64 laptop, and the resulting program classified one test flow of each class. The test "
        "program only reads its input from a file if the path has no spaces, so the script copies the "
        "sample files into the example folder first. Table 4.7 lists the output. The samples are the "
        "first test flow of each class and were not chosen for a good result [22].")
    r.table("Output of the compiled C++ library for one held-out flow per class",
            ["Sample", "Top prediction", "Score", "Inference time"],
            [["benign", "benign", "0.9999", "37 µs"],
             ["ddos", "ddos", "1.0000", "26 µs"],
             ["dos_hulk", "dos_hulk", "0.982", "36 µs"],
             ["ssh_patator", "ssh_patator", "0.996", "80 µs"],
             ["ftp_patator", "uncertain (benign 0.33)", "below 0.6", "26 µs"],
             ["portscan", "dos_hulk (wrong)", "0.915", "29 µs"]],
            widths=[3.2, 4.6, 2.6, 3.2])
    r.para(
        "Four of the six flows were classified correctly with high confidence. The FTP-Patator flow was "
        "uncertain, and the PortScan flow was labelled DoS Hulk, which agrees with PortScan having the "
        "lowest F1 score in Studio. Six flows only show that the library builds and runs correctly; the "
        "accuracy figure for the model is the one from model testing. On a real device the raw flow "
        "features would be imputed and scaled with the exported parameters before calling the classifier.")
    r.figure_placeholder("Terminal output of the compiled C++ library under WSL2", "Ubuntu terminal output")

    r.section("Joint Training Compared with Sequential Learning")
    r.para(
        "The Edge Impulse model saw all six classes at the same time and reached a weighted F1 of 0.94 on "
        "its test data. The sequential models reach a macro-F1 of 0.20 to 0.29 after Task 3. The numbers "
        "come from different test sets and are not directly comparable, but the gap is large enough to be "
        "clear: most of the drop of the sequential models is caused by forgetting, not by limited model "
        "capacity, since a network of the same size learns all six classes well when they are presented "
        "together. EWC closes only a small part of this gap.")


    # ================================================================ 5. CONCLUSION
    r.chapter_heading("Conclusion")
    r.section("Summary")
    r.para(
        "This project built a class-incremental intrusion detection benchmark from 1,629,225 CIC-IDS2017 "
        "flows, with three sequential tasks, a fixed six-class output and careful control of leakage "
        "through duplicate records and preprocessing. A compact 20,838-parameter network was trained with "
        "naive fine-tuning and with Elastic Weight Consolidation over three seeds, in two feature settings. "
        "The trained model was served through a validated inference API and a dashboard, and the same "
        "data was taken through the full Edge Impulse workflow of the course guide, from CSV ingestion to "
        "an EON compiled C++ library that was built and run.")
    r.section("Main Findings")
    r.bullets([
        "Naive sequential training forgets earlier attacks completely in the class-incremental setting. "
        "After Task 3 it detects no DoS Hulk, PortScan or DDoS flows.",
        "EWC mitigates this forgetting but does not remove it. With the port feature it lowered forgetting "
        "from 19.92% to 17.94%, raised global accuracy from 66.41% to 68.98% (p = 0.019) and raised "
        "macro-F1 from 0.248 to 0.294. Without the port the gains were small and not significant.",
        "Task accuracy overstates retention on imbalanced IDS data. Per-class recall and macro-F1 are "
        "needed to see that some attacks are no longer detected.",
        "A network of the same size trained on all classes together reaches a weighted F1 of 0.94, so the "
        "limiting factor is forgetting, not capacity.",
        "The model fits easily on a Cortex-M33 microcontroller: 1 ms, 2.2 KB RAM and 90.3 KB flash in "
        "float32. Int8 quantisation failed on unbounded scaled features, which is worth checking before "
        "quantising any model trained on raw network statistics.",
    ])
    r.section("Limitations")
    r.bullets([
        "All results come from one recorded dataset. The system does not capture or classify live traffic.",
        "Learning happens offline. The deployed models are fixed and do not update on the device.",
        "Three seeds give limited statistical power, and the λ search used a single seed.",
        "Only one continual learning method was evaluated, with a short training budget of three epochs "
        "per task.",
        "The Edge Impulse model uses a sample of the data and is trained jointly, so it shows the "
        "deployment path and a reference result rather than continual learning on the device.",
    ])
    r.section("Future Work")
    r.bullets([
        "Add a small replay memory of stored flows per class alongside EWC, which is expected to reduce "
        "recency bias in the class-incremental setting.",
        "Compare EWC with other methods such as Synaptic Intelligence [10] and Learning without "
        "Forgetting [7].",
        "Apply a signed logarithm before scaling so that the model can be quantised to int8.",
        "Connect a flow exporter to a live interface and stream flows to the inference service to test "
        "real-time detection.",
        "Use Edge Impulse versioning and retraining pipelines to deliver an updated model to the device "
        "each time a new task is learned.",
        "Evaluate on newer datasets such as CIC-IDS2018 to check whether the findings hold.",
    ])

    # ================================================================ REFERENCES
    r.chapter_heading("References", numbered=False)
    refs = [
        "J. Kirkpatrick et al., \"Overcoming catastrophic forgetting in neural networks,\" Proceedings of "
        "the National Academy of Sciences, vol. 114, no. 13, pp. 3521–3526, 2017.",
        "I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, \"Toward generating a new intrusion detection "
        "dataset and intrusion traffic characterization,\" in Proc. 4th Int. Conf. Information Systems "
        "Security and Privacy (ICISSP), 2018, pp. 108–116.",
        "M. McCloskey and N. J. Cohen, \"Catastrophic interference in connectionist networks: The "
        "sequential learning problem,\" Psychology of Learning and Motivation, vol. 24, pp. 109–165, 1989.",
        "R. M. French, \"Catastrophic forgetting in connectionist networks,\" Trends in Cognitive "
        "Sciences, vol. 3, no. 4, pp. 128–135, 1999.",
        "G. I. Parisi, R. Kemker, J. L. Part, C. Kanan, and S. Wermter, \"Continual lifelong learning "
        "with neural networks: A review,\" Neural Networks, vol. 113, pp. 54–71, 2019.",
        "G. M. van de Ven, T. Tuytelaars, and A. S. Tolias, \"Three types of incremental learning,\" "
        "Nature Machine Intelligence, vol. 4, pp. 1185–1197, 2022.",
        "Z. Li and D. Hoiem, \"Learning without forgetting,\" IEEE Transactions on Pattern Analysis and "
        "Machine Intelligence, vol. 40, no. 12, pp. 2935–2947, 2018.",
        "S.-A. Rebuffi, A. Kolesnikov, G. Sperl, and C. H. Lampert, \"iCaRL: Incremental classifier and "
        "representation learning,\" in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), "
        "2017, pp. 2001–2010.",
        "D. Lopez-Paz and M. Ranzato, \"Gradient episodic memory for continual learning,\" in Advances in "
        "Neural Information Processing Systems (NeurIPS), vol. 30, 2017.",
        "F. Zenke, B. Poole, and S. Ganguli, \"Continual learning through synaptic intelligence,\" in "
        "Proc. 34th Int. Conf. Machine Learning (ICML), 2017, pp. 3987–3995.",
        "A. Chaudhry, P. K. Dokania, T. Ajanthan, and P. H. S. Torr, \"Riemannian walk for incremental "
        "learning: Understanding forgetting and intransigence,\" in Proc. European Conf. Computer Vision "
        "(ECCV), 2018, pp. 532–547.",
        "A. L. Buczak and E. Guven, \"A survey of data mining and machine learning methods for cyber "
        "security intrusion detection,\" IEEE Communications Surveys & Tutorials, vol. 18, no. 2, "
        "pp. 1153–1176, 2016.",
        "G. Engelen, V. Rimmer, and W. Joosen, \"Troubleshooting an intrusion detection dataset: the "
        "CICIDS2017 case study,\" in Proc. IEEE Security and Privacy Workshops (SPW), 2021, pp. 7–12.",
        "A. H. Lashkari, G. Draper-Gil, M. S. I. Mamun, and A. A. Ghorbani, \"Characterization of Tor "
        "traffic using time based features,\" in Proc. 3rd Int. Conf. Information Systems Security and "
        "Privacy (ICISSP), 2017, pp. 253–262.",
        "S. Hymel et al., \"Edge Impulse: An MLOps platform for tiny machine learning,\" in Proc. Machine "
        "Learning and Systems (MLSys), 2023.",
        "R. David et al., \"TensorFlow Lite Micro: Embedded machine learning for TinyML systems,\" in "
        "Proc. Machine Learning and Systems (MLSys), 2021.",
        "A. Paszke et al., \"PyTorch: An imperative style, high-performance deep learning library,\" in "
        "Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019.",
        "D. P. Kingma and J. Ba, \"Adam: A method for stochastic optimization,\" in Proc. Int. Conf. "
        "Learning Representations (ICLR), 2015.",
        "J. L. Ba, J. R. Kiros, and G. E. Hinton, \"Layer normalization,\" arXiv:1607.06450, 2016.",
        "I. Turasov, \"Edge Impulse: Industrial Productivity Solutions Guide,\" Edge Impulse, course "
        "reference material for Edge AI Analytics (MMDM25B305).",
        "Edge Impulse, \"Tabular data\", \"CSV Wizard\" and \"EON Compiler,\" Edge Impulse Documentation. "
        "[Online]. Available: https://docs.edgeimpulse.com (accessed Nov. 2026).",
        "Edge Impulse, \"example-standalone-inferencing-linux,\" GitHub repository. [Online]. Available: "
        "https://github.com/edgeimpulse/example-standalone-inferencing-linux (accessed Nov. 2026).",
        "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning "
        "Research, vol. 12, pp. 2825–2830, 2011.",
    ]
    for i, ref in enumerate(refs, 1):
        p = fmt(doc.add_paragraph(), align=WD_ALIGN_PARAGRAPH.LEFT, after=6, spacing=1.15)
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        set_run_font(p.add_run(f"[{i}]\t{ref}"), size=11)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUT))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    build()
