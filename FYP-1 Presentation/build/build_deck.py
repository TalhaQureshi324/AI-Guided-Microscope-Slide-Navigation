"""Build the FYP-1 deck: 20 main slides, a divider and 8 backup slides.

Output: FYP-1 Presentation/FYP-1_Presentation.pptx (+ PNG previews in a temp dir)
Run prep_figs.py first (figures), then this with the project's python
(needs python-pptx and Pillow):
    python "FYP-1 Presentation/build/build_deck.py"
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from deckkit import H, MONO, SANS, Deck, Para, R, W  # noqa: E402

FIG = HERE / "figures"
OUT = HERE.parent / "FYP-1_Presentation.pptx"
PREVIEW = Path(tempfile.gettempdir()) / "fyp1_preview"

D = Deck(scale=150)
INK, PRI, ACC = D.INK, D.PRIMARY, D.ACCENT
TXT, MUT, RULE, TINT = D.TEXT, D.MUTED, D.RULE, D.TINT
PRIL, PRIXL, INK2 = D.PRIMARY_L, D.PRIMARY_XL, D.INK2
OD, ODM = D.ON_DARK, D.ON_DARK_MUTED
L, CW = 0.6, 12.133
MAIN = 20
_n = {"fig": 0, "tab": 0}
CURVE = json.loads((FIG / "rl_learning_curve.json").read_text(encoding="utf-8"))   # written by prep_rl_figs.py


def num(s):
    if s.number > MAIN + 1:
        return f"B{s.number - MAIN - 1}"
    return f"{s.number:02d} / {MAIN}"


def header(s, tag, title, claim=None):
    s.text(L, 0.40, 9.5, 0.26, tag, size=12, font=MONO, color=PRI, name="tag")
    s.text(L, 0.68, CW, 0.6, title, size=30, bold=True, color=INK, name="title")
    if claim:
        s.text(L, 1.33, CW, 0.34, claim, size=17, color=MUT, name="claim")


def footer(s, text=""):
    if text:
        s.text(L, 6.97, 10.3, 0.28, text, size=12, color=MUT, name="footer")
    s.text(11.3, 6.97, 1.433, 0.28, num(s), size=12, font=MONO, color=MUT, align="r")


def hair(s, x, y, w):
    s.line(x, y, x + w, y, RULE, 0.75)


def figcap(s, x, y, w, text, h=0.44, size=12):
    _n["fig"] += 1
    s.text(x, y, w, h, f"Fig. {_n['fig']}. {text}", size=size, color=MUT, name=f"figcap{_n['fig']}")


def tabcap(s, x, y, w, text, h=0.28, size=12):
    _n["tab"] += 1
    s.text(x, y, w, h, f"Table {_n['tab']}. {text}", size=size, color=MUT, name=f"tabcap{_n['tab']}")


def item(s, x, y, w, lead, desc, desc_h, lead_size=17, desc_size=15, lead_color=INK):
    """Row-list item: bold lead, description, hairline. Returns the next y."""
    lead_h = lead_size / 72 * 1.33 + 0.04
    s.text(x, y, w, lead_h, lead, size=lead_size, bold=True, color=lead_color, name=f"lead:{lead[:24]}")
    s.text(x, y + lead_h + 0.02, w, desc_h, desc, size=desc_size, color=TXT, name=f"desc:{lead[:24]}")
    ny = y + lead_h + 0.02 + desc_h + 0.12
    hair(s, x, ny, w)
    return ny + 0.14


def bullet(s, x, y, w, text, size=13, color=TXT, h=0.3):
    s.rect(x, y + 0.1, 0.09, 0.09, fill=PRI)
    s.text(x + 0.22, y, w - 0.22, h, text, size=size, color=color, name=f"bul:{text[:20]}")


def box(s, x, y, w, h, title, sub, fill=None, line=None, tcolor=INK, scol=MUT, tsize=15):
    s.rect(x, y, w, h, fill=fill, line=line, lw=1.25, radius=0.08)
    paras = [Para([R(title, bold=True)], align="c")]
    if sub:
        paras.append(Para([R(sub, size=12, color=scol)], align="c"))
    s.text(x + 0.1, y + 0.08, w - 0.2, h - 0.16, paras, size=tsize, color=tcolor, align="c",
           anchor="m", name=f"box:{title}")


def arrow(s, x1, y1, x2, y2, color=None, lw=1.5):
    s.line(x1, y1, x2, y2, color or PRI, lw, arrow=True)


def pill(s, x, y, w, h, label, color, fill=None, size=12, font=SANS):
    s.rect(x, y, w, h, fill=fill, line=color, lw=1.0, radius=h / 2)
    s.text(x + 0.08, y, w - 0.16, h, label, size=size, font=font, color=color, align="c",
           anchor="m", name=f"pill:{label[:16]}")


# =====================================================================  01
s = D.slide(dark=True, name="Title")
s.pic(FIG / "cover_40x.jpg", 7.5, 0, W - 7.5, H, mode="cover", name="cover")
s.text(0.8, 0.85, 6.2, 0.3, "FINAL YEAR PROJECT I  ·  PRESENTATION", size=13, font=MONO, color=ODM)
s.text(0.8, 1.4, 6.1, 2.5, "AI-Guided Microscope Slide Navigation", size=44, bold=True, color=OD,
       spacing=0.95, name="title")
s.text(0.8, 4.0, 5.9, 1.2, "Finding the monolayer region of a peripheral blood smear on a manually "
       "operated microscope", size=20, color=ODM, name="subtitle")
s.line(0.8, 5.38, 6.4, 5.38, INK2, 1.0)
s.text(0.8, 5.58, 6.0, 0.34, [[R("Presented by   ", color=ODM), R("[Name · Roll number]", color=OD)]],
       size=16, name="presenter")
s.text(0.8, 5.96, 6.0, 0.34, [[R("Supervisor     ", color=ODM), R("[Supervisor name]", color=OD)]],
       size=16, name="supervisor")
s.text(0.8, 6.34, 6.0, 0.34, [[R("Details        ", color=ODM), R("[Department · Date]", color=OD)]],
       size=16, name="affiliation")
s.notes("0:20. Good morning. Our project helps a person using an ordinary, hand-operated microscope "
         "find the right place to examine on a blood smear, and keep track of where they have been, "
         "without any motorised stage. Replace the three bracketed lines on this slide before the "
         "presentation. The image is a real 40x field from our own slide.")

# =====================================================================  02
s = D.slide(name="Problem")
header(s, "02 · PROBLEM INTRODUCTION", "Only the monolayer is worth examining",
       "A smear has three zones, judging one field takes seconds, and a manual microscope reports no position.")
zones = [("field_thick.jpg", "TOO THICK", "Cells clump into masses; shape and counts are unreliable", PRI),
         ("field_mono.jpg", "MONOLAYER", "One cell layer, evenly spaced: the area used for examination", ACC),
         ("field_thin.jpg", "TOO THIN", "Sparse, flattened and distorted cells", MUT)]
for i, (f, lab, desc, col) in enumerate(zones):
    x = L + i * 4.17
    s.pic(FIG / f, x, 1.88, 3.83, 2.155, mode="cover", name=f"zone{i}")
    s.text(x, 4.12, 3.83, 0.36, lab, size=19, bold=True, color=col, name=f"zonelab{i}")
    s.text(x, 4.5, 3.83, 0.6, desc, size=14, color=MUT, name=f"zonedesc{i}")
s.rect(0, 5.25, W, 1.45, fill=TINT)
for i, (v, lab) in enumerate([("10.9 s", "for Cellpose-SAM to segment one 1080p field on our GPU [1], [2]"),
                              ("33 ms", "between camera frames at 30 frames per second"),
                              ("0", "stage-position sensors: the position must come from the image itself")]):
    x = 0.9 + i * 4.1
    s.text(x, 5.4, 3.8, 0.64, v, size=34, bold=True, color=PRI, name=f"stat{i}")
    s.text(x, 6.1, 3.8, 0.56, lab, size=14, color=TXT, name=f"statlab{i}")
footer(s, "Images: operator-labelled fields from our own slides (1920 × 1080). The monolayer as the "
          "examination area for the differential: [16].")
s.notes("1:10. Start with the three pictures. The thick end, the monolayer and the thin end are the "
         "three zones of a smear; the differential is read in the monolayer (CLSI H20-A2 [16]). Then "
         "the two constraints that shaped everything: Cellpose needs 10.9 s for one 1080p frame on our "
         "GPU while the camera delivers 30 frames a second, and the microscope has no stage read-out, "
         "so the system has to work out the position from the images. Transition: why does this matter.")

# =====================================================================  03
s = D.slide(name="Motivation")
header(s, "03 · MOTIVATION", "Finding it by eye is slow and unrecorded",
       "The operator repeats one loop hundreds of times, and nothing stores the result of the judgement.")
nodes = [("1", "Move the stage", "by hand, no read-out", 0.9, 2.25),
         ("2", "Stop and focus", "check one field", 4.0, 2.25),
         ("3", "Judge the field", "thick, monolayer, thin", 4.0, 4.7),
         ("4", "Remember it", "nothing is stored", 0.9, 4.7)]
for (n, t, sub, x, y) in nodes:
    s.rect(x, y, 2.4, 1.05, fill=None, line=PRI, lw=1.25, radius=0.08)
    s.text(x + 0.16, y + 0.1, 2.1, 0.26, n, size=12, font=MONO, color=PRI)
    s.text(x + 0.16, y + 0.36, 2.1, 0.32, t, size=17, bold=True, color=INK)
    s.text(x + 0.16, y + 0.68, 2.1, 0.28, sub, size=13, color=MUT)
arrow(s, 3.36, 2.775, 3.92, 2.775)
arrow(s, 5.2, 3.36, 5.2, 4.62)
arrow(s, 3.96, 5.225, 3.4, 5.225)
arrow(s, 2.1, 4.64, 2.1, 3.38)
figcap(s, L, 6.0, 5.9, "The operator's loop today: step 4 does not exist, so the search is repeated "
       "for every slide.", h=0.6)
y = 1.9
for lead, desc in [("It is repeated constantly",
                    "Our own logs hold 800 analysed fields from 78 sessions, each one a stop-and-judge."),
                   ("It rests on the operator",
                    "The three-zone call is visual; reading cells in the wrong zone gives the wrong picture."),
                   ("Nothing assists the manual microscope",
                    "Published help assumes a scanned slide and a computer-controlled stage [12]–[15].")]:
    y = item(s, 7.1, y, 5.63, lead, desc, 0.86)
footer(s, "")
s.notes("0:50. The interesting part is not the classification itself. It is that a manual microscope "
         "tells you nothing about where you are, and the operator has to hold the map in their head. "
         "Our logs alone contain 800 stop-and-judge events. Published navigation help exists, but it "
         "all assumes a scanned slide. Transition: what data we could get.")

# =====================================================================  04
s = D.slide(name="Dataset")
header(s, "04 · DATASET AND EVALUATION SETUP", "Five datasets, all captured by us",
       "We found no public benchmark for this task, so every image is from our own slides and camera.")
rows = [["Dataset", "Content", "Used for"],
        ["Static set", "10 images, 1920 × 1080", "Cellpose baseline"],
        ["Video", "1 sweep, 7,036 frames, 196.7 s", "Video pipeline"],
        ["Live sessions", "78 logs, 800 analysed fields", "GUI development"],
        ["Cross-magnification", "10×, 40× and 100× of one region", "Objective ratio"],
        ["RL field set", "100 labelled fields, 3 slides", "Classifier, policy"]]
s.table(L, 1.95, [2.1, 3.0, 2.5], rows, [0.4] + [0.44] * 5)
tabcap(s, L, 4.62, 7.6, "Datasets collected and used.")
item(s, L, 4.98, 3.7, "Hardware",
     "Intel i5-7400, GTX 1080 Ti (11 GB), USB camera at 800 × 448; objectives 10×, 40× and 100×.",
     0.82, lead_size=15, desc_size=14)
item(s, 4.5, 4.98, 3.7, "Metrics",
     "Time per frame and per field; registration error in pixels; accuracy and recall; navigation "
     "success and mean steps.", 0.82, lead_size=15, desc_size=14)
y = item(s, 8.75, 1.95, 3.98, "Splits",
         "RL field set: leave-one-slide-out, train on two slides and test on the third. Policy: trained "
         "in a simulator, tested on 6,000 fresh simulated slides.", 1.1, lead_size=15, desc_size=14)
s.text(8.75, y + 0.02, 3.98, 0.3, "Labelled RL fields per slide", size=15, bold=True)
unit = 0.055
for i, (name, mono, thin, thick) in enumerate([("S001", 17, 18, 10), ("S002", 10, 5, 10), ("S003", 10, 10, 10)]):
    yy = y + 0.44 + i * 0.4
    s.text(8.75, yy, 0.75, 0.3, name, size=12, font=MONO, color=TXT, anchor="m")
    s.text(9.4, yy, 0.45, 0.3, str(mono + thin + thick), size=12, font=MONO, color=MUT, anchor="m", align="r")
    x = 9.95
    for v, col in ((mono, ACC), (thin, PRI), (thick, PRIL)):
        s.rect(x, yy + 0.02, v * unit, 0.26, fill=col)
        x += v * unit
ly = y + 0.44 + 3 * 0.4 + 0.04
for i, (lab, col) in enumerate([("monolayer", ACC), ("too thin", PRI), ("too thick", PRIL)]):
    s.rect(9.2 + i * 1.15, ly + 0.07, 0.13, 0.13, fill=col)
    s.text(9.37 + i * 1.15, ly, 1.05, 0.28, lab, size=12, color=TXT)
figcap(s, 8.75, ly + 0.38, 3.98, "Class mix of the labelled field set (100 fields).", h=0.46)
footer(s, "The live-session labels are the system's own; human labels were never recorded (slide 16).")
s.notes("1:25. Be explicit here. There is no public benchmark for navigating a manual microscope to a "
         "monolayer, so we cannot share a test set with published work: all data is our own. The 800 "
         "live fields carry the system's own labels, not ground truth. The RL set is split by physical "
         "slide, because fields of one slide are near-duplicates and a random split would leak. "
         "Transition: what others have done with the digitised version of the problem.")

# =====================================================================  05
s = D.slide(name="Related work")
header(s, "05 · RELATED WORK AND STATE OF THE ART", "Published navigation assumes a scanned slide",
       "RL agents can look anywhere on a digital slide; our system has to earn every position on a live microscope.")
cols = [("[12]  AAAI 2023", "RLogist",
         "Deep reinforcement learning for a fast observation strategy on whole-slide images: which "
         "regions to look at, and in what order.", "A digitised slide with random access to any region."),
        ("[13]  arXiv 2024", "HistoGym",
         "An open-source Gymnasium environment in which an agent examines whole-slide image regions in "
         "sequence for histopathology tasks.", "The same, as a simulator: tiles of a scanned slide."),
        ("[14]  arXiv 2023", "Dual attention + RL",
         "A hard-attention RL model selects multi-resolution glimpses of a histology slide for "
         "classification, reading under 10 % of it at high power.", "Digitised slides; the goal is a slide-level label.")]
for i, (tag, name, what, assumes) in enumerate(cols):
    x = L + i * 4.13
    s.text(x, 1.95, 3.8, 0.28, tag, size=12, font=MONO, color=PRI)
    s.text(x, 2.25, 3.8, 0.5, name, size=20, bold=True, color=INK)
    s.text(x, 2.82, 3.8, 1.5, what, size=15, color=TXT, name=f"what{i}")
    hair(s, x, 4.42, 3.8)
    s.text(x, 4.56, 3.8, 0.28, "What it assumes", size=13, bold=True, color=MUT)
    s.text(x, 4.86, 3.8, 0.6, assumes, size=14, color=TXT, name=f"assume{i}")
    if i < 2:
        s.line(x + 3.97, 1.95, x + 3.97, 5.3, RULE, 0.75)
s.rect(0, 5.55, W, 1.2, fill=TINT)
s.text(0.9, 5.72, 5.4, 0.28, "Their setting", size=13, bold=True, color=MUT)
s.text(0.9, 6.0, 5.4, 0.62, "Random access to any region of a digital slide.", size=16, bold=True, color=INK)
s.text(6.9, 5.72, 5.6, 0.28, "Our setting", size=13, bold=True, color=MUT)
s.text(6.9, 5.98, 5.83, 0.66, "Live camera, manual stage, 2–5 s per analysis, no position sensors.", size=16,
       bold=True, color=PRI)
footer(s, "Sources: [12]–[14]. Descriptions follow the papers' abstracts and the project notes.")
s.notes("1:20. For each work, one sentence on what it does, then the gap. RLogist learns where to look "
         "on a whole-slide image; HistoGym is an RL environment built on whole-slide images; the dual "
         "attention model learns which glimpses of a slide to classify. All of them work on files "
         "produced by a scanner, so the agent can jump anywhere. We work on a live optical microscope "
         "where every position must be earned by moving the stage and estimated from the camera. "
         "Note: [14] was checked at abstract level only.")

# =====================================================================  06
s = D.slide(name="Latest works")
header(s, "06 · LATEST TWO WORKS", "The newest tools still stop at the digital slide",
       "Cellpose-SAM is the segmenter we run unchanged; GIANT shows where slide navigation is heading.")
s.line(6.66, 1.95, 6.66, 6.78, RULE, 0.75)
s.text(L, 1.95, 5.8, 0.28, "[2]  bioRxiv 2025", size=12, font=MONO, color=PRI)
s.text(L, 2.25, 5.8, 0.5, "Cellpose-SAM", size=22, bold=True, color=INK)
s.pic(FIG / "cellpose_overlay.jpg", L, 2.8, 5.85, 1.85, mode="cover", name="cpsam")
s.text(6.95, 1.95, 5.7, 0.28, "[15]  arXiv 2025", size=12, font=MONO, color=PRI)
s.text(6.95, 2.25, 5.7, 0.5, "GIANT", size=22, bold=True, color=INK)
gy, gp = 2.8, 0.64
for i, t in enumerate(["Whole-slide image on disk", "Agent picks a region and a magnification",
                       "Evidence is summed into an answer"]):
    s.rect(6.95, gy + i * gp, 5.5, 0.46, fill=None, line=PRI, lw=1.25, radius=0.08)
    s.text(7.05, gy + i * gp, 5.3, 0.46, t, size=14, color=INK, align="c", anchor="m")
    if i < 2:
        arrow(s, 9.7, gy + i * gp + 0.48, 9.7, gy + (i + 1) * gp - 0.02)
s.line(12.45, gy + 2 * gp + 0.23, 12.62, gy + 2 * gp + 0.23, PRI, 1.25)
s.line(12.62, gy + 2 * gp + 0.23, 12.62, gy + gp + 0.23, PRI, 1.25)
s.line(12.62, gy + gp + 0.23, 12.47, gy + gp + 0.23, PRI, 1.25, arrow=True)
figcap(s, L, 4.7, 5.85, "Cellpose-SAM outlines on one real field.", h=0.24)
figcap(s, 6.95, 4.7, 5.6, "GIANT's loop, after its abstract: it repeats until it can answer.", h=0.24)
for x, w, gives, lacks in [
        (L, 5.85, "A segmenter that works on our stain and magnification without retraining: 933–1,118 "
                  "cells per field.",
         "Any judgement of field quality, and any idea where the field sits on the slide."),
        (6.95, 5.6, "A general recipe for looking at a slide region by region: choose, look, accumulate "
                    "evidence.",
         "A physical stage: it selects crops from a file, so there is no position to estimate and "
         "nothing to move.")]:
    s.text(x, 5.0, w, 0.28, "Gives us", size=14, bold=True, color=ACC)
    s.text(x, 5.29, w, 0.56, gives, size=14, color=TXT, name=f"gives{x}")
    s.text(x, 5.9, w, 0.28, "Does not give us", size=14, bold=True, color=PRI)
    s.text(x, 6.19, w, 0.6, lacks, size=14, color=TXT, name=f"lacks{x}")
footer(s, "Sources: [2], [15].")
s.notes("1:05. We did not invent a segmenter. Cellpose-SAM is the newest generalist model and it "
         "segments our red blood cells unchanged; what it lacks is any notion of whether a field is "
         "good or where it is. GIANT, from 2025, lets a multimodal model navigate a scanned slide by "
         "choosing regions; it is the closest published idea to our goal, but there is no stage to "
         "move. So our contribution sits above the first and outside the second. (GIANT was read at "
         "abstract level only.)")

# =====================================================================  07
s = D.slide(name="Our take")
header(s, "07 · OUR TAKE ON THE PROBLEM", "Two pipelines, one map",
       "Track position from every frame; judge only the fields that matter; never let the slow one block the fast one.")
s.text(L, 1.95, 5.9, 2.2, [[R("Position must come from ", color=INK), R("the image stream itself", color=PRI),
                            R(", and it must ", color=INK), R("never wait for analysis", color=PRI), R(".", color=INK)]],
       size=28, bold=True, spacing=1.02, name="statement")
hair(s, L, 4.22, 5.9)
s.text(L, 4.36, 5.9, 0.86, "That is the hypothesis: a fast pipeline that always knows where you are, a slow "
       "one that occasionally says what you are looking at, and one map between them.", size=15, color=TXT)
s.pic(FIG / "map_survey_40x.png", L, 5.3, 5.9, 1.38, mode="contain", name="surveymap")
steps = [("1", "Perceive", "Classify each field: Cellpose-SAM, spatial features and a count rule give "
          "TOO THICK, MONOLAYER, TOO THIN or UNCERTAIN.", "built"),
         ("2", "Map", "Register fields, grow one monolayer region, and keep the 40× survey and the 100× "
          "view on a single map.", "operator-tested"),
         ("3", "Guide", "An RL policy walks toward the monolayer from the per-field class.", "simulation")]
y = 1.95
for n, t, d, status in steps:
    s.text(6.9, y - 0.1, 0.8, 0.76, n, size=40, bold=True, color=PRIL)
    s.text(7.75, y, 3.2, 0.36, t, size=20, bold=True, color=INK)
    pill(s, 11.1, y, 1.633, 0.32, status, PRI if status != "simulation" else MUT)
    s.text(7.75, y + 0.4, 4.98, 0.86, d, size=14, color=TXT, name=f"step{n}")
    y += 1.6
    if n != "3":
        hair(s, 6.9, y - 0.2, 5.83)
figcap(s, L, 6.7, 5.9, "Real survey map (14 Oct 2026): green is the monolayer region.", h=0.24)
s.notes("1:10. Our bet was that reliability comes from separating two pipelines: a fast one that "
         "always knows where you are, and a slow one that occasionally says what you are looking at. "
         "The small map is a real survey: fields classified as monolayer merge into one green region. "
         "Everything we built follows from that. We did it in this order: perceive, map, guide. The "
         "first two are done and tested on the microscope; the third is done in simulation. "
         "Transition: the system that came out of it.")

# =====================================================================  08
s = D.slide(name="Architecture")
header(s, "08 · SYSTEM ARCHITECTURE", "A fast pipeline that tracks, a slow one that judges",
       "Every analysed field hands over a trusted position; the live pose never waits for one.")
ya, yb, bh = 2.2, 4.5, 1.0
rowA = [("Camera", "≈30 fps, 800 × 448"), ("Phase-correlation tracking", "4.6–5.8 ms per frame"),
        ("Live pose", "anchor + (cum − anchor cum)"), ("Map", "field of view, containment, banner")]
for i, (t, sub) in enumerate(rowA):
    box(s, 0.9 + i * 2.9, ya, 2.3, bh, t, sub, fill=PRI, tcolor=OD, scol=PRIXL)
    if i < 3:
        arrow(s, 0.9 + i * 2.9 + 2.36, ya + bh / 2, 0.9 + (i + 1) * 2.9 - 0.06, ya + bh / 2)
rowB = [("Field selection", "still view, minimum interval"), ("Fast screen", "≈50 ms, skips blur"),
        ("Cellpose-SAM", "2–5 s per field"), ("Features + rule", "≈0.6 s, four classes"),
        ("Trusted anchor", "image-verified position")]
for i, (t, sub) in enumerate(rowB):
    last = i == len(rowB) - 1
    box(s, 0.9 + i * 2.25, yb, 1.95, bh, t, sub, fill=None, line=ACC if last else PRI,
        tcolor=ACC if last else INK)
    if not last:
        arrow(s, 0.9 + i * 2.25 + 2.01, yb + bh / 2, 0.9 + (i + 1) * 2.25 - 0.06, yb + bh / 2)
arrow(s, 2.05, ya + bh + 0.06, 1.875, yb - 0.06)
s.text(2.35, 3.42, 3.9, 0.56, "each frame leaves the camera with the pose measured at capture", size=13, color=MUT)
s.line(10.875, yb - 0.06, 10.875, 3.95, ACC, 1.5)
s.line(10.875, 3.95, 7.85, 3.95, ACC, 1.5)
s.line(7.85, 3.95, 7.85, ya + bh + 0.06, ACC, 1.5, arrow=True)
s.text(8.1, 3.42, 3.9, 0.5, "a verified anchor corrects the pose (same session only)", size=13, color=ACC)
s.rect(0, 5.8, W, 1.0, fill=TINT)
s.text(0.9, 5.95, 11.6, 0.34, [[R("live = anchor + (cumulative − anchor_cumulative)", font=MONO, bold=True,
                                 color=PRI)]], size=15)
s.text(0.9, 6.33, 11.6, 0.3, "Filled boxes run on every frame; outlined boxes run on selected fields. "
       "Only the green anchor may move the pose.", size=13, color=TXT)
footer(s, "Methods: phase correlation [5], [6]; verification with SIFT [3].")
s.notes("1:30. Walk the top row: every frame is tracked against a stable reference by phase "
         "correlation, in about five milliseconds, and gives the live pose. Walk the bottom row: only "
         "when the view is still does a field go through the screen, Cellpose, the features and the "
         "rule, which takes seconds. The green path is the key idea: an analysed field hands over a "
         "trusted position, and the live pose is always the anchor plus the displacement measured "
         "since that anchor. Only anchors from the current session are accepted, so a late result "
         "cannot pull the map backwards. Transition: what we simply ran, versus what we built.")

# =====================================================================  09
s = D.slide(name="Reproduced")
header(s, "09 · REPRODUCED RESULTS FROM EXISTING METHODS", "We ran the authors' code, unchanged",
       "Cellpose 4.2.1.1 with the Cellpose-SAM model (cpsam_v2) at default settings, inside our pipeline.")
s.text(L, 1.95, 5.2, 0.3, "Cellpose time per field vs input size", size=15, bold=True)
for i, (lab, v) in enumerate([("1920 px", 10.9), ("1280 px", 5.1), ("960 px", 2.6)]):
    yy = 2.45 + i * 0.72
    s.text(L, yy, 1.0, 0.44, lab, size=14, color=TXT, anchor="m")
    s.rect(1.7, yy + 0.07, 3.0 * v / 10.9, 0.3, fill=PRI if i == 0 else PRIL)
    s.text(1.7 + 3.0 * v / 10.9 + 0.1, yy, 1.2, 0.44, f"{v} s", size=15, bold=True, color=INK, anchor="m")
figcap(s, L, 4.72, 5.2, "Inference time of Cellpose-SAM for one field, by input width (GTX 1080 Ti, float32).")
s.text(L, 5.42, 5.2, 0.9, "Counts at 1280 and 960 px stay within ±71 cells (about 9 %) of the full-resolution "
       "count, and the score within 0.025.", size=14, color=TXT)
rows = [["What we ran", "Result"],
        ["Static set: 10 images, 1920 × 1080", "933–1,118 cells per field (mean 1,034)"],
        ["Cross-check on one image", "941 cells in the authors' GUI, 940 in our script"],
        ["Video: 7,036 frames at 1080p", "29.7 minutes for the 78 selected fields"],
        ["Live camera at 800 × 448", "35.8 fps capture held; about 5 s per field"]]
s.table(6.3, 1.95, [2.75, 3.68], rows, [0.4] + [0.58] * 4)
tabcap(s, 6.3, 4.78, 6.43, "Runs made with the authors' code, inside our pipeline.")
s.text(6.3, 5.2, 6.43, 0.6, "The model was not retrained or fine-tuned. Everything after this slide is our "
       "own work.", size=14, color=TXT)
footer(s, "Sources: project benchmark logs, 27 Sep – 1 Oct 2026. Model: [1], [2].")
s.notes("1:25. Say plainly which line is which. We ran the authors' model; we did not retrain it. On our "
         "ten images it finds between 933 and 1,118 cells per field. Time falls with input size, and "
         "the counts at reduced resolution differ by about nine percent, which is why the live system "
         "analyses smaller frames. In the live GUI the camera kept 35.8 frames per second while "
         "Cellpose ran on selected fields. Our contribution starts above this model.")

# =====================================================================  10
s = D.slide(name="Quantitative I")
header(s, "10 · QUANTITATIVE RESULTS (1 OF 2)", "What the numbers changed",
       "Each failure was measured on real data before it was fixed.")
stats = [("1 / 7", "7 / 7", "real captures registered in the operator's seven-field scan, before and after the repair"),
         ("83.6 px", "100.1 px", "of a 100 px slow drift kept by live tracking, before and after"),
         ("8–13 s", "113 ms", "worst gap between camera frames, before and after the idle-loop fix")]
for i, (before, after, lab) in enumerate(stats):
    yy = 1.95 + i * 1.6
    s.text(L, yy, 4.2, 0.58, [[R(before, color=MUT), R("  →  ", color=PRI), R(after, color=PRI, bold=True)]],
           size=28, bold=True, name=f"before{i}")
    s.text(L, yy + 0.62, 4.2, 0.84, lab, size=14, color=TXT, name=f"blab{i}")
    hair(s, L, yy + 1.46, 4.2)
rows = [["Experiment", "Measure", "Result"],
        ["Video keyframe selection", "frames analysed", "7,036 → 78"],
        ["Feature extraction modes", "time per field", "0.57 s live vs 5.9 s detailed; 0 of 78 classes changed"],
        ["GPU worker pool, 4 fields", "total time", "1 worker 20.4 s · 2 workers 19.1 s · 4 workers 29.7 s"],
        ["Registration, synthetic shifts", "position error", "0.0 px, for shifts up to 300 px"],
        ["Live tracking, parked", "drift over 300 frames", "0.00 px"],
        ["Position check, real image pair", "inliers · time", "118 · 150–230 ms"]]
s.table(5.2, 1.95, [2.6, 1.7, 3.23], rows, [0.4] + [0.6] * 6)
tabcap(s, 5.2, 6.08, 7.53, "Our experiments.")
footer(s, "Hardware: GTX 1080 Ti, float32, OpenCV 4.11. Values from the project test logs.")
s.notes("1:35. Walk one row at a time. Left: three before-and-after numbers. Seven real captures once "
         "gave one registered field; the repair gives seven of seven. A slow drift of half a pixel per "
         "frame was losing a sixth of its distance; now 100.1 of 100 px is kept. And the worst freeze "
         "went from up to thirteen seconds to 113 milliseconds. Right: the cheaper wins. Keyframe "
         "selection cuts 7,036 frames to 78. The live feature mode is ten times faster than the "
         "detailed one and changed none of the 78 classes. Two GPU workers are the sweet spot; four "
         "are slower because they saturate the card.")

# =====================================================================  11
s = D.slide(name="Registration")
header(s, "11 · REGISTRATION, WITHIN AND ACROSS MAGNIFICATIONS", "Where is this field on the map?",
       "Phase correlation wraps and SIFT needs scale assistance; both were measured before being trusted.")
s.pic(FIG / "sift_matches_40_100.png", L, 1.92, 5.6, 1.66, mode="contain", name="siftmatch")
figcap(s, L, 3.66, 5.6, "SIFT matches between the 40× frame (left) and the 100× view (right), with scale "
       "assistance: 129 matches.", h=0.5)
rows = [["Pair", "Inliers", "Ratio", "Error", "Cells matched"],
        ["10× → 40×", "579", "0.88", "0.66 px", "96 %"],
        ["10× → 100×, direct", "52", "0.96", "0.24 px", "98 %"],
        ["40× → 100×", "123", "0.95", "1.16 px", "99 %"]]
s.table(L, 4.28, [1.8, 0.75, 0.75, 0.9, 1.4], rows, [0.34] + [0.36] * 3, header_size=12)
tabcap(s, L, 5.74, 5.6, "Cross-magnification registration (SIFT, scale-assisted).", h=0.26)
s.text(L, 6.12, 5.6, 0.52, "Scale assistance is what makes these matches possible; a Cellpose check "
       "confirms the same cells coincide.", size=13, color=TXT)
s.pic(FIG / "sift_locate_40_100.png", 6.95, 1.92, 5.6, 3.15, mode="contain", name="siftloc")
figcap(s, 6.5, 5.12, 6.23, "The 100× footprint located inside the 40× frame: green box from SIFT with "
       "MAGSAC (standalone experiment).", h=0.5)
yy = 5.68
for t in ["Measured 40× → 100× ratio: 2.45×, against 2.5× nominal",
          "Direct and composed placements agree: IoU 0.981, 0.45 px apart",
          "One region on one slide: a calibration, not a population statistic"]:
    bullet(s, 6.5, yy, 6.23, t)
    yy += 0.34
footer(s, "Images: outputs of the SIFT experiment, 14 Oct 2026. Methods: [3]–[10].")
s.notes("1:30. Two registration problems. Within one magnification, phase correlation wraps, so a "
         "260-pixel move once looked like a 220-pixel move the other way; we pad to twice the frame and "
         "verify every field with ORB, and after that repair 7 of the operator's 7 real captures "
         "registered. Across magnifications (this slide): the left image shows SIFT matches between the "
         "40× frame and the 100× view; the table gives inliers, reprojection error, and a Cellpose check "
         "that the same cells land on each other; the right image is the result, the 100× footprint "
         "found inside the 40× frame. The measured ratio, 2.45, replaced the nominal 2.5. Caveat: one "
         "region on one slide.")

# =====================================================================  12
s = D.slide(name="One map")
header(s, "12 · ONE MAP FOR 40× AND 100×", "Switch objective without losing the map",
       "The map is always drawn in 40× pixels; the 100× view is a small box inside it, 0.408 × the frame.")
s.pic(FIG / "map_one_map_100x.png", L, 1.9, CW, 1.92, mode="contain", name="onemap")
figcap(s, L, 3.88, CW, "Operator test on the microscope, 4 Dec 2026, rendered by the app's map panel. "
       "Orange: uncertain fields; green: the monolayer. The cyan box is the 100× view, located by SIFT "
       "(329 inliers, 291 ms). Dashed: fields placed by cumulative displacement.", h=0.46)
chain = ["40× survey", "click 100×", "switching: tracking frozen", "objective ready", "position verified",
         "exploring 100×"]
for i, t in enumerate(chain):
    x = L + i * 1.28
    s.text(x, 4.58, 1.1, 0.26, str(i + 1), size=12, font=MONO, color=PRI, align="c")
    s.rect(x, 4.88, 1.1, 0.96, fill=PRI if i in (0, 5) else None, line=PRI, lw=1.0, radius=0.08)
    s.text(x + 0.07, 4.88, 0.96, 0.96, t, size=12, bold=True, color=OD if i in (0, 5) else INK, align="c",
           anchor="m", name=f"chain{i}")
    if i < len(chain) - 1:
        arrow(s, x + 1.13, 5.36, x + 1.25, 5.36, PRI, 1.25)
s.text(L, 5.98, 7.5, 0.8, "A lost lock re-arms after five still frames; a verified anchor drops to "
       "ESTIMATED after any loss. Capture is refused while the objective is switching.", size=13, color=TXT)
s.text(8.6, 4.62, 4.13, 0.3, "The banner reports one of six positions:", size=14, bold=True, color=INK)
labels = ["FULLY INSIDE", "APPROACHING EDGE", "PARTIALLY OUTSIDE", "OUTSIDE", "ENTERING UNSCANNED",
          "POSITION UNKNOWN"]
for i, t in enumerate(labels):
    pill(s, 8.6 + (i % 2) * 2.1, 5.0 + (i // 2) * 0.4, 2.0, 0.32, t, ACC if i == 0 else MUT, font=MONO)
s.text(8.6, 6.24, 4.13, 0.3, "The distance to the edge is reported in micrometres.", size=12, color=MUT)
footer(s, "Source: the session's scan map and exploration log (outputs/live_session_20261204_111230).")
s.notes("1:40. Slow down here; this is the main technical result. The map is always in 40× pixels. Click "
         "100×: tracking freezes and the old objective stays until OBJECTIVE READY. The position is then "
         "verified by SIFT inside the 40× frame saved at the switch, here with 329 inliers in 291 ms, "
         "and the small cyan box is the 100× view. The banner then reports where the whole 100× "
         "footprint sits relative to the monolayer. Be ready for two questions. First, most outlines are "
         "dashed: those fields were placed by cumulative displacement because consecutive captures "
         "overlapped too little to register, so in this session no trusted monolayer region was drawn "
         "(slide 16). Second, the log records a SIFT scale of 0.440 against the configured 0.408; this "
         "was not investigated.")

# =====================================================================  13
s = D.slide(name="Quantitative II (RL)")
header(s, "13 · QUANTITATIVE RESULTS (2 OF 2): RL NAVIGATION", "The learned policy holds up where rules break",
       "Q-learning under a rule shield against three baselines; 6,000 fresh simulated slides each [11].")
base, top = 5.5, 2.5
for v in (0, 50, 100):
    yy = base - (base - top) * v / 100
    s.line(1.75, yy, 6.15, yy, RULE, 0.75)
    s.text(L, yy - 0.13, 1.0, 0.26, f"{v} %", size=12, color=MUT, align="r")
cats = [(["RL agent"], 99.0, 97.2), (["hand-written", "rule"], 99.1, 96.6),
        (["naive fixed", "rule"], 99.5, 0.5), (["random", "policy"], 57.8, 57.8)]
for i, (name, a, b) in enumerate(cats):
    xc = 2.3 + i * 1.12
    for j, (v, col) in enumerate(((a, PRI), (b, PRIL))):
        x = xc + (j - 0.5) * 0.46 - 0.2
        hgt = (base - top) * v / 100
        s.rect(x, base - hgt, 0.4, max(hgt, 0.015), fill=col)
        s.text(x - 0.14, base - hgt - 0.27, 0.68, 0.25, f"{v:.1f}", size=12, bold=True, color=INK, align="c")
    s.text(xc - 0.56, base + 0.08, 1.12, 0.56, name, size=12, color=TXT, align="c", name=f"cat{i}")
for i, (lab, col) in enumerate((("normal slide", PRI), ("reversed slide", PRIL))):
    s.rect(1.75 + i * 1.75, 1.98, 0.14, 0.14, fill=col)
    s.text(1.95 + i * 1.75, 1.9, 1.6, 0.28, lab, size=13, color=TXT)
figcap(s, L, 6.12, 5.8, "Success rate by slide orientation (simulated).", h=0.28)
s.text(6.7, 1.95, 6.03, 0.3, "Field classifier, leave-one-slide-out accuracy", size=15, bold=True)
cls = [("18 features + logistic regression", 85, ACC), ("mask features only", 71, PRIL),
       ("same model, augmented crops", 72, PRIL), ("CNN ensemble", 60, PRIL)]
for i, (name, v, col) in enumerate(cls):
    yy = 2.42 + i * 0.5
    s.text(6.7, yy, 3.0, 0.36, name, size=13, color=TXT, anchor="m", name=f"cls{i}")
    s.rect(9.75, yy + 0.04, 1.95 * v / 100, 0.28, fill=col)
    s.text(9.75 + 1.95 * v / 100 + 0.08, yy, 0.9, 0.36, f"{v} %", size=13, bold=True, color=INK, anchor="m")
figcap(s, 6.7, 4.45, 6.03, "Field classifier on an unseen slide (100 labelled fields, 3 slides).", h=0.28)
rows = [["Policy", "Success", "Mean steps", "False confirms"],
        ["RL agent (Q-learning)", "98.1 %", "12.98", "0.7 %"],
        ["Hand-written gradient rule", "97.8 %", "13.00", "0.6 %"],
        ["Naive fixed rule", "50.2 %", "5.37", "1.0 %"],
        ["Random policy", "57.8 %", "17.93", "0.9 %"]]
s.table(6.7, 4.9, [2.45, 0.95, 1.1, 1.53], rows, [0.36] + [0.36] * 4, header_size=12)
footer(s, "Simulation only: the policy has not been run on the microscope. Source: RL model/outputs/policy_report.md.")
s.notes("1:35. We implemented Q-learning and the logistic regression ourselves. Left: the naive rule, "
         "'thick means go right', collapses to half a percent on a reversed slide; the learned agent "
         "keeps 97.7 percent. Right: the deployed field classifier reaches 85 percent on a slide it has "
         "never seen, where a CNN ensemble reaches 60. Table: overall the agent is 0.3 points ahead of "
         "the hand-written rule, 98.1 against 97.8, in the same number of steps, so the gain from "
         "learning is small here; the deployed policy passes all 17 behaviour checks, which the learned "
         "table alone did not. Say it plainly: this is simulation only, and on one stress condition, a "
         "narrow band with big steps, the two tie.")

# =====================================================================  14
s = D.slide(name="Qualitative")
header(s, "14 · QUALITATIVE RESULTS", "What the system produces",
       "Real outputs from the microscope camera, plus one run of the RL app on a simulated slide.")
s.pic(FIG / "stitch_strip.jpg", L, 1.9, CW, 1.32, mode="contain", name="stitch")
figcap(s, L, 3.28, CW, "Stitched mosaic of consecutive 40× fields from one live session (26 Nov 2026), "
       "exported by the app.", h=0.28)
trio = [("cellpose_overlay.jpg", "Cellpose-SAM outlines on one real field (Windows Camera capture, 24 Sep 2026)."),
        ("sift_all_locations.png", "One region at 10×, with the 40× (green) and 100× (red) footprints located inside it."),
        ("rl_gui_sim.jpg", "RL app on a simulated slide: the banner names the state and the next move.")]
for i, (f, cap) in enumerate(trio):
    x = L + i * 4.17
    s.pic(FIG / f, x, 3.7, 3.83, 2.155, mode="cover", name=f"q{i}")
    figcap(s, x, 5.94, 3.83, cap, h=0.5)
footer(s, "Left and centre: hardware. Right: simulation.")
s.notes("1:10. One sentence each. Top: the app can export a stitched strip of the fields it has seen. "
         "Left: Cellpose-SAM on a real field. Centre: the cross-magnification experiment, one region "
         "with both higher-power footprints found inside it. Right: the RL app on a simulated slide; "
         "the banner says what it thinks and what to do next.")

# =====================================================================  15
s = D.slide(name="Experiments and progress")
header(s, "15 · EXPERIMENTS AND PROGRESS", "Four things failed, and each one set the design",
       "Kept: what passed on the microscope. Reverted or disabled: what did not.")
s.text(L, 1.95, 5.85, 0.34, "Kept: passed on the microscope", size=18, bold=True, color=ACC)
s.text(6.88, 1.95, 5.85, 0.34, "Reverted or disabled: and why", size=18, bold=True, color=PRI)
kept = [("Two-pipeline tracking", "22–27 fps on the real camera, no freezes."),
        ("Verified objective switch", "The 100× view located inside the 40× frame."),
        ("Registration repair", "7 of 7 real captures placed; 0.0 px on synthetic shifts."),
        ("Count-priority rule", "A clean 933-cell field is no longer called TOO THICK.")]
failed = [("Phase 14A continuous tracking", "Refused fields while lost, so monolayer frames vanished. Reverted."),
          ("First one-map rewrite", "The 100× window froze until analysis. Reverted."),
          ("READY before the turret turned", "Lock on old optics; found with real timers, fixed by re-locking."),
          ("Detailed merge analysis", "5.3 s per field, changed 0 of 78 classes. Off in live mode.")]
for x, items in ((L, kept), (6.88, failed)):
    yy = 2.45
    for lead, desc in items:
        s.text(x, yy, 5.85, 0.3, lead, size=15, bold=True, color=INK, name=f"lead:{lead[:16]}")
        s.text(x, yy + 0.3, 5.85, 0.32, desc, size=13, color=TXT, name=f"desc:{lead[:16]}")
        hair(s, x, yy + 0.66, 5.85)
        yy += 0.78
s.line(6.66, 1.95, 6.66, 5.5, RULE, 0.75)
tl = [("24 Sep", "project start"), ("28 Sep", "video prototype"), ("30 Sep", "live GUI"),
      ("12 Oct", "map and revisit"), ("3 Dec", "one map"), ("4 Dec", "operator test"),
      ("5 Dec", "RL navigator")]
s.line(1.3, 6.28, 12.0, 6.28, PRI, 1.25)
for i, (d, lab) in enumerate(tl):
    x = 1.3 + i * (10.7 / (len(tl) - 1))
    s.oval(x - 0.07, 6.21, 0.14, 0.14, fill=ACC if i == 5 else PRI)
    s.text(x - 0.9, 5.94, 1.8, 0.26, d, size=12, font=MONO, color=PRI, align="c")
    s.text(x - 0.9, 6.42, 1.8, 0.28, lab, size=12, color=TXT, align="c")
footer(s, "")
s.notes("1:15. Present the failures as the reason the final design exists. Phase 14A was a large "
         "continuous-tracking rewrite; it refused fields whenever it was unsure, so monolayer frames "
         "disappeared from the map, and it was reverted. The first one-map rewrite froze the 100× "
         "window until analysis; also reverted. The READY-before-turret bug was intermittent and only "
         "showed with real timers. The detailed merge analysis cost five seconds a field and changed "
         "nothing, so it is off in live mode. The last point on the timeline is the RL navigation "
         "model of 5 December: built and tested on a virtual stage, not yet on the microscope.")

# =====================================================================  16
s = D.slide(name="Analysis and limitations")
header(s, "16 · ANALYSIS AND LIMITATIONS", "Counts confirm monolayer but cannot reject clumps",
       "The classifier is a set of operator-calibrated rules; no human ground truth was ever recorded.")
box(s, L, 2.0, 3.7, 0.7, "Cellpose RBC count between 800 and 1,000?", None, line=PRI, tsize=14)
s.rect(4.8, 2.0, 1.55, 0.7, fill=ACC, line=None, radius=0.08)
s.text(4.9, 2.0, 1.35, 0.7, "MONOLAYER", size=15, bold=True, color=OD, align="c", anchor="m")
arrow(s, 4.36, 2.35, 4.74, 2.35)
s.text(4.38, 2.03, 0.5, 0.26, "yes", size=12, color=MUT)
arrow(s, 2.45, 2.76, 2.45, 3.34)
s.text(2.58, 2.9, 0.5, 0.26, "no", size=12, color=MUT)
box(s, L, 3.4, 3.7, 0.7, "Does a second signal agree on thick or thin?", None, line=PRI, tsize=14)
s.rect(4.8, 3.4, 1.55, 0.7, fill=PRI, line=None, radius=0.08)
s.text(4.85, 3.4, 1.45, 0.7, "TOO THICK or TOO THIN", size=13, bold=True, color=OD, align="c", anchor="m")
arrow(s, 4.36, 3.75, 4.74, 3.75)
s.text(4.38, 3.43, 0.5, 0.26, "yes", size=12, color=MUT)
arrow(s, 2.45, 4.16, 2.45, 4.74)
s.text(2.58, 4.3, 0.5, 0.26, "no", size=12, color=MUT)
s.rect(1.25, 4.8, 2.4, 0.6, fill=TINT, line=None, radius=0.08)
s.text(1.35, 4.8, 2.2, 0.6, "UNCERTAIN", size=15, bold=True, color=INK, align="c", anchor="m")
figcap(s, L, 5.56, 5.9, "The count-priority rule. A clumped field (20 masks) and a clean 933-cell field "
       "were both misclassified by the earlier two-of-four vote.", h=0.6)
s.text(6.9, 1.95, 5.83, 0.34, "Limitations", size=18, bold=True, color=INK)
yy = 2.45
for lead, desc in [("No human ground truth", "Label files are empty; thresholds were set by the operator."),
                   ("One slide scores 60 %", "Slide S002: 8 of its 10 monolayer fields read as thick."),
                   ("RL is simulation-only", "Only exercised on a virtual stage; 17 of 17 behaviour checks pass."),
                   ("Scale is estimated", "Pixels per micron were never calibrated with a stage micrometer."),
                   ("The green layer needs overlap", "12 of 14 test fields were provisional, so no region was drawn.")]:
    s.text(6.9, yy, 5.83, 0.28, lead, size=15, bold=True, color=PRI, name=f"llead:{lead[:14]}")
    s.text(6.9, yy + 0.29, 5.83, 0.3, desc, size=13, color=TXT, name=f"lim:{lead[:14]}")
    hair(s, 6.9, yy + 0.64, 5.83)
    yy += 0.86
footer(s, "The last limitation was found while preparing this presentation and is not yet fixed.")
s.notes("1:10. Analysis: counts fail on clumps. A clumped field defeated segmentation with twenty masks, "
         "and a clean 933-cell field was called too thick by the old vote. So the rule now confirms a "
         "monolayer on the count alone, and only decides thick against thin with a second signal. "
         "Limitations, honestly: no human ground truth was ever recorded, one slide scores 60 percent, "
         "the RL results are simulation-only, the scale is estimated, and in the 4 Dec test most fields "
         "were provisional so the green layer stayed empty. We found the last one while preparing these "
         "slides.")

# =====================================================================  17
s = D.slide(name="Next steps")
header(s, "17 · NEXT STEPS", "From simulation to the microscope",
       "Five steps, ordered by the risk they remove.")
steps = [("Run the RL navigator on the microscope",
          "The app is built and tested on a virtual stage; the first session on a real slide is still to do.",
          "next", PRI),
         ("Label more slides",
          "20–30 fields per slide from at least ten slides, thick and thin zones included.", "data", MUT),
         ("Record human ground truth and recalibrate",
          "Fill the label files, then refit the count gates against them.", "data", MUT),
         ("Calibrate scale with a stage micrometer",
          "Measure pixels per micron at 40× and 100× instead of estimating them.", "calibration", MUT),
         ("Finish whole-slide scanning and stitching",
          "Pose graph, robust least squares and OME-TIFF export are designed; 2 of 17 phases done.", "in progress", PRI)]
yy = 1.95
for i, (t, d, chip, col) in enumerate(steps):
    s.text(L, yy - 0.08, 0.75, 0.7, str(i + 1), size=34, bold=True, color=PRIL)
    s.text(1.45, yy, 8.6, 0.34, t, size=18, bold=True, color=INK, name=f"nstitle{i}")
    s.text(1.45, yy + 0.37, 8.6, 0.3, d, size=14, color=TXT, name=f"nsd{i}")
    pill(s, 10.5, yy + 0.02, 2.233, 0.32, chip, col)
    yy += 0.95
    if i < 4:
        hair(s, 1.45, yy - 0.1, 11.28)
footer(s, "")
s.notes("1:05. The order removes the biggest risk first. One: the RL navigator app is built and tested "
         "on a virtual stage; run it on the real microscope and check that its first instruction points "
         "the right way. Two and three: more "
         "labelled slides and real human ground truth, then refit the count gates. Four: a stage "
         "micrometer for the scale. Five: finish the whole-slide scanning and stitching sub-project, "
         "which is designed with two of seventeen phases done.")

# =====================================================================  18
s = D.slide(name="Timeline")
header(s, "18 · TIMELINE (THESIS-II)", "Sixteen weeks, five workstreams",
       "A proposed schedule, to be agreed with the supervisor.")
gx, gw = 4.3, 8.43
wk = gw / 16
for w in (1, 4, 8, 12, 16):
    x = gx + (w - 1) * wk
    s.line(x, 2.3, x, 6.45, RULE, 0.75)
    s.text(x - 0.5, 1.95, 1.0, 0.26, f"week {w}", size=12, font=MONO, color=MUT, align="c")
tasks = [("Labels and human ground truth", 1, 5, PRI), ("Scale calibration", 3, 5, PRI),
         ("Whole-slide stitching core", 4, 9, PRI), ("RL navigator live on hardware", 6, 10, PRI),
         ("Hardware validation and report", 11, 16, ACC)]
for i, (name, a, b, col) in enumerate(tasks):
    yy = 2.45 + i * 0.82
    s.text(L, yy, 3.5, 0.44, name, size=15, color=TXT, anchor="m")
    x, w = gx + (a - 1) * wk, (b - a + 1) * wk - 0.05
    s.rect(x, yy + 0.02, w, 0.4, fill=col, radius=0.06)
    s.text(x + 0.1, yy + 0.02, w - 0.2, 0.4, f"weeks {a}–{b}", size=12, bold=True, color=OD, anchor="m")
footer(s, "Week 1 is the start of Thesis-II. Dates are proposals.")
s.notes("0:55. Sixteen weeks. Labels and ground truth come first because everything downstream is "
         "measured against them. Calibration is a short task in weeks three to five. The stitching "
         "core runs in parallel, weeks four to nine. The RL navigator goes live on hardware in weeks "
         "six to ten, once the labels exist. Validation and writing take the last six weeks. These "
         "dates are proposals.")

# =====================================================================  19
s = D.slide(name="References")
header(s, "19 · REFERENCES", "References")
refs = [
    "[1]  C. Stringer, T. Wang, M. Michaelos, and M. Pachitariu, \u201cCellpose: a generalist algorithm for cellular segmentation,\u201d Nature Methods, vol. 18, no. 1, pp. 100–106, 2021, doi: 10.1038/s41592-020-01018-x.",
    "[2]  M. Pachitariu et al., \u201cCellpose-SAM: superhuman generalization for cellular segmentation,\u201d bioRxiv 2025.04.28.651001, doi: 10.1101/2025.04.28.651001, May 2025.",
    "[3]  D. G. Lowe, \u201cDistinctive image features from scale-invariant keypoints,\u201d International Journal of Computer Vision, vol. 60, no. 2, pp. 91–110, 2004.",
    "[4]  E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, \u201cORB: an efficient alternative to SIFT or SURF,\u201d in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2011, pp. 2564–2571.",
    "[5]  C. D. Kuglin and D. C. Hines, \u201cThe phase correlation image alignment method,\u201d in Proc. IEEE Conf. Cybernetics and Society, 1975, pp. 163–165.",
    "[6]  B. S. Reddy and B. N. Chatterji, \u201cAn FFT-based technique for translation, rotation, and scale-invariant image registration,\u201d IEEE Trans. Image Processing, vol. 5, no. 8, pp. 1266–1271, 1996.",
    "[7]  M. A. Fischler and R. C. Bolles, \u201cRandom sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography,\u201d Communications of the ACM, vol. 24, no. 6, pp. 381–395, 1981.",
    "[8]  D. Barath, J. Matas, and J. Noskova, \u201cMAGSAC: marginalizing sample consensus,\u201d in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2019, pp. 10197–10206.",
    "[9]  M. Muja and D. G. Lowe, \u201cFast approximate nearest neighbors with automatic algorithm configuration,\u201d in Proc. Int. Conf. Computer Vision Theory and Applications (VISAPP), 2009, pp. 331–340.",
    "[10]  K. Zuiderveld, \u201cContrast limited adaptive histogram equalization,\u201d in Graphics Gems IV. Academic Press, 1994, pp. 474–485.",
    "[11]  C. J. C. H. Watkins and P. Dayan, \u201cQ-learning,\u201d Machine Learning, vol. 8, pp. 279–292, 1992.",
    "[12]  B. Zhao, J. Zhang, D. Ye, J. Cao, X. Han, Q. Fu, and W. Yang, \u201cRLogist: fast observation strategy on whole-slide images with deep reinforcement learning,\u201d in Proc. 37th AAAI Conf. Artificial Intelligence, vol. 37, no. 3, 2023, doi: 10.1609/aaai.v37i3.25467.",
    "[13]  Z. B. Liu et al., \u201cHistoGym: a reinforcement learning environment for histopathological image analysis,\u201d arXiv:2408.08847, Aug. 2024.",
    "[14]  M. Raza, R. Awan, R. M. S. Bashir, T. Qaiser, and N. M. Rajpoot, \u201cDual attention model with reinforcement learning for classification of histology whole-slide images,\u201d arXiv:2302.09682, 2023.",
    "[15]  T. A. Buckley, K. R. Weihrauch, K. Latham, A. Z. Zhou, P. A. Manrai, and A. K. Manrai, \u201cNavigating gigapixel pathology images with large multimodal models,\u201d arXiv:2511.19652, 2025.",
    "[16]  Clinical and Laboratory Standards Institute, Reference Leukocyte (WBC) Differential Count (Proportional) and Evaluation of Instrumental Methods; Approved Standard, 2nd ed. H20-A2, 2007.",
]
s.text(L, 1.5, 5.95, 5.3, [Para([R(r)], after=0.05) for r in refs[:8]], size=12, color=TXT, name="refsL")
s.text(6.95, 1.5, 5.78, 5.3, [Para([R(r)], after=0.05) for r in refs[8:]], size=12, color=TXT, name="refsR")
footer(s, "[1]–[11] methods and tools the code uses. [12]–[15] consulted for related work; [14] and [15] at abstract level only.")
s.notes("0:30. Do not read these aloud. [1] to [11] are the published algorithms behind the tools our "
         "code uses; [12] to [15] are the works we consulted for related work. [16] is the standard "
         "for the manual differential. Before the presentation, read [14] and [15] in full so you can "
         "answer questions on them.")

# =====================================================================  20
s = D.slide(name="Appendix-1")
header(s, "20 · APPENDIX-1", "Appendix-1: links and work breakdown",
       "Everything needed to reproduce and audit the project.")
yy = 1.95
for lead, desc, mono in [("GitHub", "github.com/TalhaQureshi324/AI-Guided-Microscope-Slide-Navigation", True),
                         ("In the repository", "Source code, test scripts, README, the work log (memory.md) and the "
                          "RL navigation model (folder RL model).", False),
                         ("Overleaf report", "[add the Overleaf link here]", False),
                         ("Backup slides", "B1 bugs that shaped the design · B2 RL stress tests · B3 classifier detail · "
                          "B4 test suites · B5 chronology · B6 RL app · B7 closed-loop test · B8 RL status", False)]:
    s.text(L, yy, 5.9, 0.3, lead, size=16, bold=True, color=INK)
    s.text(L, yy + 0.32, 5.9, 0.62, desc, size=13, color=PRI if mono else TXT, name=f"app:{lead}")
    hair(s, L, yy + 0.9, 5.9)
    yy += 1.02
rows = [["Workstream", "Owner"],
        ["Perception pipeline: Cellpose, features, rules", "[name]"],
        ["Live GUI and job manager", "[name]"],
        ["Scan map, registration, mosaic", "[name]"],
        ["One map for 40× and 100×", "[name]"],
        ["RL field classifier and policy", "[name]"],
        ["Whole-slide scanning and stitching", "[name]"]]
s.table(6.95, 1.95, [3.55, 2.28], rows, [0.4] + [0.52] * 6)
tabcap(s, 6.95, 5.52, 5.83, "Work breakdown by member (fill in the names).")
footer(s, "In the repository since 5 Dec 2026: the RL model (branch RL-1, merged into main). "
          "The stitching sub-project is still a local folder.")
s.notes("0:35. Point at the repository and say the work log in it records every decision with its "
         "date. Fill in the Overleaf link and the names in the table before presenting. The RL "
         "navigation model is in the same repository since 5 December, in the folder RL model, with "
         "its README, tests and reports; its labelled dataset is not included.")

# =====================================================================  21 divider
s = D.slide(dark=True, name="Backup divider")
s.pic(FIG / "cover_40x.jpg", 9.6, 0, W - 9.6, H, mode="cover", name="cover")
s.text(0.9, 1.6, 8.0, 0.3, "BACKUP SLIDES", size=13, font=MONO, color=ODM)
s.text(0.9, 2.0, 8.5, 1.0, "For the questions", size=44, bold=True, color=OD)
yy = 3.3
for n, t in [("B1", "Bugs that shaped the design, with causes and fixes"),
             ("B2", "RL policy: stress tests, sanity checks, closed-loop run"),
             ("B3", "Classifier detail: recall, per-slide accuracy, robustness"),
             ("B4", "Test suites and how to run them"),
             ("B5", "Chronology with commits"),
             ("B6", "RL app: one instruction per field, confirmed by the project's rule"),
             ("B7", "Closed-loop test of the RL app on a virtual microscope"),
             ("B8", "Where the RL navigator stands")]:
    s.text(0.9, yy, 0.8, 0.34, n, size=16, bold=True, font=MONO, color=ACC)
    s.text(1.7, yy, 7.7, 0.34, t, size=17, color=OD)
    yy += 0.46

# =====================================================================  B1
s = D.slide(name="B1 bugs")
header(s, "BACKUP B1 · BUGS THAT SHAPED THE DESIGN", "Symptom, cause, fix",
       "Each row is a real failure from the work log; the last two are open.")
rows = [["Symptom", "Cause", "Fix"],
        ["Every result marked stale", "capture and analysis timestamps came from different clocks", "one monotonic clock"],
        ["Camera opens, no frames", "another app held the camera exclusively", "frame-verified open and auto-reconnect"],
        ["Good field scored 0.527", "density range was calibrated on 1080p frames", "density per reference field of view (0.774 after)"],
        ["ORB found no keypoints", "fed an image clipped to black during normalisation", "percentile stretch before ORB"],
        ["−260 px shift read as +220 px", "phase correlation wraps beyond half a frame", "Hanning window and 2× zero-padding"],
        ["All captures stacked at (0,0)", "job #1 reached the map after job #2", "a spatial order gate serialises map commits"],
        ["3–7 fps, 8–13 s freezes", "the GPU worker's idle loop starved the camera thread", "blocking wait on a condition variable"],
        ["100× tracking dead", "READY pressed before the turret turned", "re-lock on a still view (5 frames)"],
        ["Microns four times too large", "to_um multiplied by pixels per micron", "divide"],
        ["Map frame moved against the knob", "content displacement used without the view convention", "per-axis direction flags"],
        ["Footprints all one colour", "sweep-marker brush left set; the outline pass overpaints the fill", "open (found 4 Dec)"],
        ["Green layer absent", "12 of 14 test fields provisional: too little overlap to register", "open (found 4 Dec)"]]
s.table(L, 1.95, [3.0, 5.4, 3.6], rows, [0.34] + [0.375] * 12, size=12, header_size=12.5)
footer(s, "Source: project work log (memory.md) and the session of 4 Dec 2026.")
s.notes("Use when asked 'what was hard'. Rows 1–10 are closed. Rows 11 and 12 were found on 4 Dec "
         "while preparing the slides: the map panel leaves the sweep-marker brush set, so footprint "
         "fills come out one colour; and the green monolayer layer only appears when consecutive "
         "captures overlap enough to register.")

# =====================================================================  B2
s = D.slide(name="B2 RL stress")
header(s, "BACKUP B2 · RL POLICY DETAIL", "Stress tests, sanity checks, closed loop",
       "Success rate on 6,000 fresh simulated slides per policy and condition.")
rows = [["Condition", "RL agent", "Hand-written rule", "Naive rule"],
        ["Noisier level estimates", "97.1 % (14.8 steps)", "96.5 %", "50.0 %"],
        ["Weaker classifier", "98.8 % (12.4 steps)", "97.6 %", "49.4 %"],
        ["Narrow band, big steps", "98.8 % (9.8 steps)", "98.8 %", "50.0 %"],
        ["Rule confirms only 70 %", "97.9 % (13.3 steps)", "97.8 %", "50.2 %"],
        ["Empty glass missed 70 %", "97.0 % (13.3 steps)", "96.5 %", "49.9 %"],
        ["Long thick zone, far start", "95.7 % (16.7 steps)", "94.9 %", "49.6 %"]]
s.table(L, 1.95, [3.1, 1.9, 1.9, 1.4], rows, [0.38] + [0.4] * 6)
tabcap(s, L, 4.78, 8.3, "Stress tests: the agent leads in five of six and ties on the narrow band.", h=0.28)
item(s, L, 5.3, 8.3, "Sanity checks: 17 of 17 pass",
     "They cover first moves, reversed slides, overshoot, the smear end and wrong-way moves. The "
     "learned table alone failed the reversed-slide check, so a rule shield lets the operator's rule "
     "decide the clear-cut states.", 0.8, lead_size=15, desc_size=13)
s.text(9.1, 1.95, 3.63, 0.3, "Q-learning training", size=15, bold=True)
px0, px1, ptop, pbase = 9.72, 12.73, 2.72, 4.42
for v in (0, 50, 100):
    yy = pbase - (pbase - ptop) * v / 100
    s.line(px0, yy, px1, yy, RULE, 0.75)
    s.text(9.1, yy - 0.12, 0.56, 0.24, f"{v} %", size=11, color=MUT, align="r")
for x, lab, col, key in ((9.1, "all slides", INK, "all"), (10.2, "normal", PRI, "normal"),
                         (11.2, "reversed", PRIL, "reversed")):
    s.rect(x, 2.36, 0.12, 0.12, fill=col)
    s.text(x + 0.18, 2.28, 1.0, 0.26, lab, size=12, color=TXT)
    pts = [(px0 + (px1 - px0) * c["episode"] / 600000, pbase - (pbase - ptop) * c[key] / 100) for c in CURVE]
    for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
        s.line(xa, ya, xb, yb, col, 1.5)
    for xp, yp in pts:
        s.oval(xp - 0.035, yp - 0.035, 0.07, 0.07, fill=col)
for frac, lab in ((0, "0"), (0.5, "300k"), (1, "600k")):
    s.text(px0 + (px1 - px0) * frac - 0.3, pbase + 0.06, 0.6, 0.24, lab, size=11, color=MUT, align="c")
s.text(9.1, pbase + 0.32, 3.63, 0.24, "training episodes", size=11, color=MUT, align="r")
figcap(s, 9.1, 5.12, 3.63, "Share of simulated slides that reach a confirmed monolayer during training "
       "(60-step limit), every 40,000 episodes.", h=0.7)
s.text(9.1, 5.98, 3.63, 0.3, "Closed loop on a virtual microscope", size=15, bold=True)
for y, t in [(6.36, "Normal slide: 2\u20135 moves; reversed: 12\u201316."),
             (6.64, "12 of 12 runs confirmed; details on B7.")]:
    bullet(s, 9.1, y, 3.63, t, h=0.28)
footer(s, "Source: RL model/outputs/policy_report.md and README (tests/run_gui_smoke.py).")
s.notes("The stress table is where the comparison is honest: the learned agent leads in five of the six "
        "conditions and ties the hand-written rule on a narrow band with big steps. All seventeen "
        "sanity checks pass. The learned table alone failed the reversed-slide check, so the clear-cut "
        "states are now decided by the operator's rule, the rule shield, at no measurable cost. Top "
        "right, the training curve: the dips are real, plain Q-learning is unstable, so we use double "
        "Q-learning and keep the best snapshot after exploration ends; that table, from episode 440,000, "
        "is the one we deploy.")

# =====================================================================  B3
s = D.slide(name="B3 classifier detail")
header(s, "BACKUP B3 · CLASSIFIER DETAIL", "Where the 85 % comes from",
       "Deployed model: 18 features and logistic regression, trained on two slides, tested on the third.")
s.text(L, 1.95, 4.6, 0.3, "Accuracy on each held-out slide", size=15, bold=True)
for i, (name, v) in enumerate([("S001", 88.9), ("S002", 60.0), ("S003", 100.0)]):
    yy = 2.45 + i * 0.56
    s.text(L, yy, 0.7, 0.4, name, size=13, font=MONO, color=TXT, anchor="m")
    s.rect(1.35, yy + 0.05, 3.3 * v / 100, 0.3, fill=PRI if v >= 80 else PRIL)
    s.text(1.35 + 3.3 * v / 100 + 0.08, yy, 0.9, 0.4, f"{v:.1f} %", size=13, bold=True, color=INK, anchor="m")
figcap(s, L, 4.15, 4.6, "Per-slide accuracy of the deployed model.", h=0.28)
rows = [["Capture", "Accuracy", "Capture", "Accuracy"],
        ["clean", "83.0 %", "uneven light", "82.6 %"],
        ["dark", "84.3 %", "colour cast", "84.3 %"],
        ["bright", "88.9 %", "blurry", "80.3 %"],
        ["low contrast", "83.0 %", "noisy", "83.3 %"],
        ["high contrast", "83.0 %", "JPEG", "81.0 %"],
        ["gamma dark", "81.6 %", "gamma bright", "88.3 %"],
        ["all problems at once", "81.0 %", "", ""]]
s.table(5.7, 1.95, [1.95, 1.6, 2.0, 1.48], rows, [0.36] + [0.38] * 7)
tabcap(s, 5.7, 5.02, 7.03, "Robustness to capture problems (unseen slide, mean of three folds).")
yy = 5.45
for x, w, lead, desc in [(L, 3.85, "Recall on unseen slides",
                          "thin 82 % · monolayer 78 % · thick 97 %. Telling thick from thin, the call that "
                          "sets the direction, is 97 % correct."),
                         (4.74, 3.85, "Project count rule alone",
                          "Confirms 35 of 37 monolayer images; on most thick images it says too thin or "
                          "uncertain: clumps defeat the count."),
                         (8.88, 3.85, "Why S002 scores 60 %",
                          "8 of its 10 monolayer fields are called thick while still scoring in the "
                          "monolayer range; the rule catches all 8.")]:
    s.text(x, yy, w, 0.3, lead, size=14, bold=True, color=PRI, name=f"lead:{lead[:14]}")
    s.text(x, yy + 0.3, w, 0.8, desc, size=13, color=TXT, name=f"desc:{lead[:14]}")
footer(s, "Source: RL model/README.md, section 4.")
s.notes("If asked why S002 is low: its monolayer fields look like the thick fields of the other two "
         "slides. The model calls 8 of its 10 monolayer fields thick while still scoring them in the "
         "monolayer range, and the count rule catches all eight. This is the argument for more labelled "
         "slides.")

# =====================================================================  B4
s = D.slide(name="B4 test suites")
header(s, "BACKUP B4 · TEST SUITES", "How the system is verified",
       "Automated suites that build the real objects with production call signatures.")
rows = [["Suite", "What it checks", "Last result"],
        ["scripts/test_one_map.py", "Tracking, objective state machine, SIFT anchor, containment, banner, map panel, GUI wiring (30 groups)", "30 of 30 pass"],
        ["scripts/test_phase13.py", "Frozen survey and high-magnification containment", "pass"],
        ["scripts/test_spatial_repair.py", "Registration of the operator's 7 real captures, and of synthetic shifts", "pass"],
        ["Real-timer GUI smoke", "The full GUI with real timers, offscreen", "6 of 6 runs clean"],
        ["Real camera probe", "Frame rate and worst gap with the camera attached", "22–27 fps, worst gap 113 ms"],
        ["SIFT Approach tests", "Cross-magnification registration module (15 unit tests)", "15 pass, 98.6 s"],
        ["RL model tests", "Controller logic (146 checks); closed loop on a virtual microscope, 12 of 12 runs "
         "confirmed, 0 thread exceptions", "pass"]]
s.table(L, 1.95, [2.9, 5.7, 1.9], rows, [0.36] + [0.5] * 7, size=12, header_size=12.5)
s.text(L, 5.98, 10.5, 0.3, "Run from the repository folder", size=14, bold=True)
s.text(L, 6.34, 11.5, 0.28, "python scripts/test_one_map.py      python scripts/test_phase13.py      "
       "python scripts/test_spatial_repair.py", size=12, font=MONO, color=PRI, name="cmd1")
s.text(L, 6.66, 11.5, 0.28, "python scripts/live_app.py --backend msmf          (the application itself)",
       size=12, font=MONO, color=PRI, name="cmd2")
footer(s, "")
s.notes("The point to make: the tests build the real objects and call the production signatures, so a "
         "silent no-op patch cannot pass. Everything on this slide was run; nothing here is a "
         "hardware claim beyond the camera probe.")

# =====================================================================  B5
s = D.slide(name="B5 chronology")
header(s, "BACKUP B5 · CHRONOLOGY", "What was done, when",
       "From the git history of the main repository.")
rows = [["Date", "Milestone", "Commits"],
        ["2026-09-24", "Repository, environment, Cellpose submodule; first ten images", "3c7d25f"],
        ["2026-09-27", "Modular Cellpose pipeline, runnable scripts, README, CPU baseline", "1798f68 … ad5eeaa"],
        ["2026-10-01", "Motion-aware video prototype (built 28 Sep), results, benchmarks", "13fdb70, 08fe949, 22f1a9b"],
        ["2026-10-01", "Live camera GUI (built 29–30 Sep), job manager, two-stage pipeline", "1af854a, 55f5288"],
        ["2026-10-07", "Occupancy signal, count gate 920–1025, Phases 0–1", "d33e89a … 050dcb0"],
        ["2026-10-08", "Phases 2–6: navigation state machine, monolayer layer, boundary, view transform", "552a84a … 8c62632"],
        ["2026-10-12", "Phases 7–13: registration, coverage, mosaic, gaps, semantic map, raster", "b08ee48 … 3cff54a"],
        ["2026-10-14", "Cross-magnification SIFT experiment; spatial-layer repair", "3b42ab6, d36db27"],
        ["2026-11-25", "HUD fixes, stale overlay, count gate 850–1000", "9b821e0"],
        ["2026-12-04", "Count-priority rule, GPU idle fix, one map for 40× and 100×, work log", "ed6f76f … 682a473"],
        ["2026-12-05", "RL navigation model: classifier, Q-learning policy, controller (branch RL-1, merged)",
         "545a757 … b4e03fc"]]
s.table(L, 1.95, [1.5, 6.6, 2.5], rows, [0.36] + [0.38] * 11, size=12.5, header_size=12.5)
footer(s, "Committed 5 Dec 2026: the RL model (branch RL-1, merged into main). Not committed: the "
          "stitching sub-project and the datasets.")
s.notes("Use this for 'when did you do X'. The work was done in five blocks: static and video "
        "(September), the live GUI and job manager (end of September), the mapping roadmap Phases 0 "
        "to 13 (October), the 40× work with the one-map repair (late November to 4 December), and the "
        "RL navigation model (4 to 5 December).")

# =====================================================================  B6
s = D.slide(name="B6 RL app")
header(s, "BACKUP B6 · RL NAVIGATION APP", "One instruction per field, confirmed by the project's own rule",
       "A separate app in the folder RL model; the main program is not modified.")
banners = [("rl_banner_thin.jpg", "Thin field: \u201cMOVE LEFT\u201d, about one screen. The monolayer lies towards "
                                   "the thick side of the smear."),
           ("rl_banner_confirmed.jpg", "Model says monolayer: the rule counts 904 RBCs and confirms; four frames "
                                       "merge into one block on the map."),
           ("rl_banner_reversed.jpg", "Reversed slide: thick and \u201cthin\u201d alternate with no monolayer between; "
                                      "a safety net keeps the direction.")]
yy = 1.9
for i, (f, cap) in enumerate(banners):
    s.pic(FIG / f, L, yy, 6.0, 0.87, mode="contain", name=f"banner{i}")
    figcap(s, L, yy + 0.9, 6.0, cap, h=0.44)
    yy += 1.5
s.text(L, yy, 6.0, 0.5, [[R("Wrong move: ", bold=True),
                          R("reported live while the knob turns (\u201cDO NOT MOVE UP \u2191 - go RIGHT \u2192\u201d) "
                            "and again on the next field.")]], size=13, color=TXT, name="wrong")
s.pic(FIG / "rl_gui_confirmed.jpg", 6.95, 1.9, 5.78, 4.2, mode="contain", name="rlgui")
figcap(s, 6.95, 6.16, 5.78, "The app on a simulated slide (5 Dec 2026): banner, model verdict, the rule's "
       "answer, scan map and event log.", h=0.44)
footer(s, "Screenshots: tests/run_gui_smoke.py on the virtual stage; files in RL model/outputs/evidence. "
          "Not yet run on the real microscope.")
s.notes("Backup for 'what does the RL app actually do'. It is a separate program in the folder RL model; the "
        "main app is unchanged. Every field the operator stops on is classified in 23 milliseconds. When the "
        "model says monolayer, the project's own Cellpose rule counts the cells and confirms only between 785 "
        "and 1,015. The Q-learning policy turns the class and the trend into one instruction with a step size. "
        "Left: three real banners, for a thin field, a confirmed monolayer and a reversed slide. If the operator "
        "moves another way than asked, they are told at once and again on the next field. All of this was "
        "captured on the virtual stage, not on the microscope.")

# =====================================================================  B7
s = D.slide(name="B7 RL closed loop")
header(s, "BACKUP B7 · CLOSED-LOOP TEST", "The real app on a mock slide: 12 of 12 runs confirmed",
       "No hardware: the slide is a strip of labelled frames and a scripted operator follows the banner.")
s.pic(FIG / "rl_virtual_slide.jpg", L, 1.85, 5.9, 1.12, mode="contain", name="vslide")
figcap(s, L, 3.0, 5.9, "The mock slide: 3 thick, 4 monolayer and 2 thin labelled frames side by side, each one "
       "camera field (800 \u00d7 448), with empty glass at both ends. The camera sees one field at a time.", h=0.7)
s.pic(FIG / "rl_scan_map.png", L, 3.9, 5.9, 1.0, mode="contain", name="rlmap")
figcap(s, L, 4.96, 5.9, "Scan map of one run, drawn by the app's own panel: red = thick, green = monolayer; "
       "three confirmed frames merged into one block.", h=0.44)
for y, t in [(5.62, "Real code path: threads, motion tracking, classifier, the project's Cellpose rule, policy, map."),
             (6.16, "Scripted operator: waits for the instruction, moves as told or deliberately wrong, stops.")]:
    bullet(s, L, y, 5.9, t, h=0.5)
rows = [["Slide", "Operator starts", "Moves"],
        ["normal", "thin zone", "2"],
        ["normal", "thick zone", "5"],
        ["normal", "at the edge of the monolayer (705 RBCs)", "3"],
        ["reversed", "thick zone, one field from the smear's start", "12"],
        ["reversed", "thick zone", "16"],
        ["both", "GUI, direction check, 15 % wrong moves", "2 and 16"]]
s.table(6.95, 1.85, [1.2, 3.58, 1.05], rows, [0.38] + [0.4] * 6)
tabcap(s, 6.95, 4.68, 5.83, "Moves until the hard-coded rule confirms the monolayer (final code).")
s.text(6.95, 5.2, 5.83, 0.3, "Two endless loops found by this test, then fixed", size=15, bold=True, color=PRI)
for y, t in [(5.62, "Reversed slide started near the smear's start: 46 moves without an end \u2192 now 12\u201316."),
             (6.16, "Start right at the monolayer's edge: 22 moves of small steps \u2192 now 3.")]:
    bullet(s, 6.95, y, 5.83, t, h=0.5)
footer(s, "Source: RL model/README.md, section 4 (sessions final_strip_normal, final_strip_reversed, "
          "gui_smoke_normal, gui_smoke_reversed).")
s.notes("Backup for 'how was it tested in closed loop'. Without hardware: the slide is a strip of labelled "
        "frames, and a scripted operator waits for the instruction, moves as told and stops. The real app runs "
        "unchanged, with its threads, tracking, classifier, the Cellpose rule, the policy and the map. Twelve of "
        "twelve runs confirmed the monolayer: the normal slide in two to five moves, the reversed slide in twelve "
        "to sixteen. This test found two endless loops that the simulator's own checks had missed; both are fixed "
        "in the controller and covered by logic tests.")

# =====================================================================  B8
s = D.slide(name="B8 RL status")
header(s, "BACKUP B8 · RL NAVIGATOR STATUS", "Where the RL navigator stands (5 December 2026)",
       "Built, tested in simulation and in the repository; the real microscope is the open step.")
stages = [("Field classifier", "85 % on an unseen slide", True),
          ("Rule confirmation", "project rule, unchanged", True),
          ("Q-learning policy", "98.1 %, 17 of 17 checks", True),
          ("Controller and map", "146 checks, merged blocks", True),
          ("Real microscope", "not yet run", False)]
for i, (title, sub, done) in enumerate(stages):
    x = L + i * 2.483
    box(s, x, 1.95, 2.2, 1.05, title, sub, fill=None if done else TINT, line=RULE if done else PRI, tsize=15)
    s.oval(x + 1.84, 1.85, 0.2, 0.2, fill=ACC if done else None, line=None if done else PRI, lw=1.5)
    if i < 4:
        arrow(s, x + 2.24, 2.475, x + 2.44, 2.475)
s.oval(L, 3.3, 0.14, 0.14, fill=ACC)
s.text(L + 0.24, 3.22, 2.2, 0.3, "built and tested", size=12, color=MUT)
s.oval(L + 2.3, 3.3, 0.14, 0.14, fill=None, line=PRI, lw=1.5)
s.text(L + 2.54, 3.22, 2.2, 0.3, "not yet done", size=12, color=MUT)
s.text(L, 3.75, 4.0, 1.15, "12 / 12", size=60, bold=True, color=ACC, name="big")
s.text(L, 4.9, 4.0, 0.5, "closed-loop runs on a virtual microscope reached a monolayer the rule confirmed",
       size=13, color=TXT, name="biglab")
s.text(L, 5.55, 4.0, 0.67, "0", size=36, bold=True, color=PRI, name="zero")
s.text(L, 6.25, 4.0, 0.3, "sessions on the real microscope so far", size=13, color=TXT, name="zerolab")
s.text(5.1, 3.68, 7.63, 0.34, "Open items", size=18, bold=True, color=INK)
yy = 4.12
for lead, desc in [("Real slide", "No session on the microscope yet; the direction check is virtual-stage only."),
                   ("Gain from learning", "0.3 points over the hand-written rule; shield and safety nets are hand-written."),
                   ("Training data", "3 slides, 100 fields; 20\u201330 fields from at least ten slides is the next step."),
                   ("Labels", "The model disagrees with 9 of the 100 training labels; to review with the instructor.")]:
    s.text(5.1, yy, 7.63, 0.28, lead, size=15, bold=True, color=PRI, name=f"lead:{lead}")
    s.text(5.1, yy + 0.29, 7.63, 0.3, desc, size=13, color=TXT, name=f"desc:{lead}")
    hair(s, 5.1, yy + 0.62, 7.63)
    yy += 0.68
footer(s, "Folder RL model on GitHub since 5 Dec 2026 (branch RL-1, merged into main): code, tests, README, reports.")
s.notes("Backup for 'where does the RL work stand'. Four pieces are built and tested in simulation, and the code "
        "has been on GitHub since today. The open items are honest: nothing has run on the real microscope, the "
        "gain of the learned table over the hand-written rule is small, the training data is three slides, and "
        "nine training labels need a review with the instructor.")

# =====================================================================  save
overflow, oob = D.save(OUT, PREVIEW)
print(f"saved {OUT}  ({len(D.slides)} slides)")
print(f"previews in {PREVIEW}")
for o in overflow:
    print("OVERFLOW", o)
for o in oob:
    print("OUT OF BOUNDS", o)
if not overflow and not oob:
    print("layout checks clean")
