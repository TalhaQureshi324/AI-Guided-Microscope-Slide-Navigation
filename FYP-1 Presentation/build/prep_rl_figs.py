"""Figures of the RL navigation app for the deck (backup slides B6-B8).

Sources are files of "RL model/" that are in the repository (outputs/evidence,
outputs/sessions). The mock slide needs the labelled frames in
RL model/data/rl_dataset, which are not in the repository.

Run by prep_figs.py, or alone:
    python "FYP-1 Presentation/build/prep_rl_figs.py"
"""
import csv
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from numpy import ascontiguousarray

REPO = Path(r"C:\AI-Guided Microscope Slide Navigation")
RL = REPO / "RL model"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
EV = RL / "outputs" / "evidence"


def save(src, name, max_w=1800, crop=None):
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(OUT / name, quality=92)
    print(f"{name:<28} {im.size[0]}x{im.size[1]}")


# ---- instruction banners and the whole window (evidence JPEGs are 1300 px wide)
k = 1300 / 1500
BANNER = tuple(round(v * k) for v in (24, 18, 1020, 162))        # the banner of the 1500 px window
WINDOW = None                                                   # the whole window, event log included
save(EV / "gui_01_thin_field_move_left.jpg", "rl_banner_thin.jpg", crop=BANNER)
save(EV / "gui_02_monolayer_confirmed_merged_block.jpg", "rl_banner_confirmed.jpg", crop=BANNER)
save(EV / "gui_03_reversed_slide_safety_net.jpg", "rl_banner_reversed.jpg", crop=BANNER)
save(EV / "gui_02_monolayer_confirmed_merged_block.jpg", "rl_gui_confirmed.jpg", crop=WINDOW)

# ---- the mock slide of the virtual microscope, tile by tile
sys.path.insert(0, str(RL))
from rlnav import paths  # noqa: E402

paths.bootstrap()
from rlnav.simsources import MONO_NAMES, THICK_NAMES, THIN_NAMES, build_strip  # noqa: E402

FOV = (800, 448)
COLOR = {"EMPTY": (180, 180, 180), "THICK": (60, 60, 235), "MONO": (70, 210, 70), "THIN": (235, 140, 50)}
NAMES = {"THICK": THICK_NAMES[:3], "MONO": MONO_NAMES[:4], "THIN": THIN_NAMES[:2]}
canvas, zones = build_strip(paths.DATA_DIR, "normal", FOV)
font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 15)
font_s = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 14)
tw, th, pad, top = 420, 235, 6, 44
tiles = [(cls, "empty glass" if cls == "EMPTY" else NAMES[cls][i])
         for cls, count in zones for i in range(count)]
per_row = 7
rows = -(-len(tiles) // per_row)
sheet = Image.new("RGB", (per_row * (tw + pad) + pad, top + rows * (th + pad + 22)), (15, 15, 15))
d = ImageDraw.Draw(sheet)
d.text((pad + 2, 6), "MOCK SLIDE  -  13 camera fields side by side, left to right;  the virtual camera "
     "sees one field at a time", font=font_s, fill=(200, 200, 200))
for n, (cls, name) in enumerate(tiles):
    r, c = divmod(n, per_row)
    ox, oy = pad + c * (tw + pad), top + r * (th + pad + 22)
    x0 = n * FOV[0]
    tile = canvas[0:FOV[1], x0:x0 + FOV[0]][..., ::-1]                  # BGR -> RGB
    thumb = Image.fromarray(ascontiguousarray(tile)).resize((tw, th), Image.LANCZOS)
    sheet.paste(thumb, (ox, oy))
    d.rectangle([ox - 2, oy - 2, ox + tw + 1, oy + th + 1], outline=COLOR[cls], width=3)
    d.text((ox + 4, oy + th + 2), f"{n + 1}. {cls}", font=font, fill=COLOR[cls])
    if cls != "EMPTY":
        d.text((ox + 112, oy + th + 4), name, font=font_s, fill=(150, 150, 150))
sheet.save(OUT / "rl_virtual_slide.jpg", quality=90)
print(f"{'rl_virtual_slide.jpg':<28} {sheet.size[0]}x{sheet.size[1]}")

# ---- the scan map, drawn by the RL app's own panel from a saved session log
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from rlnav.gui_widgets import ScanMapPanel  # noqa: E402
from rlnav.scanmap import ScanMapLite  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)


def render_rl_map(session, out, size):
    """Last run of the session: every field the map held when the run stopped."""
    with open(RL / "outputs" / "sessions" / session / "fields.csv", newline="", encoding="utf-8") as fh:
        rows_ = list(csv.DictReader(fh))
    starts = [i for i, r in enumerate(rows_) if r["reg"] == "first field"]
    sm, fp = ScanMapLite(), None
    for r in rows_[starts[-1]:]:
        if r["reg"] != "first field" and r["reason"] != "NEW_FIELD":
            continue
        rule = r["rule_class"]
        fp = sm.add(float(r["x"]), float(r["y"]), 800, 448, r["cls"], rule, confirmed=rule == "MONOLAYER",
                    rbc_count=int(float(r["rbc_count"])) if r["rbc_count"] else -1)
    panel = ScanMapPanel()
    panel.setFixedSize(*size)
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    panel.set_data(sm, (fp.x, fp.y), (800, 448), None, sm.summary())
    panel.show()
    for _ in range(3):
        app.processEvents()
    img = QImage(*size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.black)
    pt = QPainter(img)
    panel.render(pt)
    pt.end()
    panel.close()
    tmp = OUT / "_tmp_rl_map.png"
    img.save(str(tmp))
    im = Image.open(tmp).convert("RGB").crop((0, 26, size[0], size[1]))    # the slide has its own caption
    px, bg, m = im.load(), (14, 16, 20), 24                                # cut the empty margin
    xs = [x for x in range(im.width) if any(px[x, y] != bg for y in range(0, im.height, 2))]
    ys = [y for y in range(im.height) if any(px[x, y] != bg for x in range(0, im.width, 2))]
    im = im.crop((max(0, min(xs) - m), max(0, min(ys) - m),
                  min(im.width, max(xs) + m + 1), min(im.height, max(ys) + m + 1)))
    im.save(OUT / out)
    tmp.unlink()
    print(f"{out:<28} {im.size[0]}x{im.size[1]}  fields={sm.count()} confirmed="
          f"{sm.summary().get('confirmed_monolayer')} blocks={len(sm.blocks())}")


render_rl_map("final_strip_normal", "rl_scan_map.png", (1800, 430))

# ---- the training curve of the policy, as numbers for the deck's own line chart
report = json.loads((RL / "outputs" / "policy_report.json").read_text(encoding="utf-8"))
curve = [{"episode": c["episode"], "all": round(100 * c["success_rate"], 1),
          "normal": round(100 * c["normal_success"], 1), "reversed": round(100 * c["reversed_success"], 1)}
         for c in report["learning_curve"]]
(OUT / "rl_learning_curve.json").write_text(json.dumps(curve), encoding="utf-8")
print(f"{'rl_learning_curve.json':<28} {len(curve)} points")
