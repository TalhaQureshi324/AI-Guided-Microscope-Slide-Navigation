"""Prepare every figure used by the deck from the project's own files.

- microscope frames / overlays / SIFT outputs: copied and downscaled
- scan maps: rendered by the application's own ScanMapPanel from saved sessions
  (read-only; no window is shown on screen)
"""
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

REPO = Path(r"C:\AI-Guided Microscope Slide Navigation")
sys.path.insert(0, str(REPO))
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
S = REPO / "outputs"
RL = REPO / "RL model"
SF = REPO / "SIFT Approach" / "outputs" / "cross_mag_registration"


def save(src, name, max_w=1800, crop=None):
    im = Image.open(src).convert("RGB")
    if crop:
        im = im.crop(crop)
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(OUT / name, quality=92)
    print(f"{name:<28} {im.size[0]}x{im.size[1]}")


save(RL / "data/rl_dataset/BS_THICK_S001_I006.jpg", "field_thick.jpg")
save(RL / "data/rl_dataset/BS_MONO_S001_I021.jpg", "field_mono.jpg")
save(RL / "data/rl_dataset/BS_THIN_S001_I001.jpg", "field_thin.jpg")
save(REPO / "SIFT Approach/40x image.jpg", "cover_40x.jpg")
save(S / "cpsam_v2_baseline/overlays/WIN_20260924_15_46_35_Pro.jpg", "cellpose_overlay.jpg",
     crop=(0, 48, 1920, 1128))
save(S / "_spatial_test_mosaic/mosaic.png", "mosaic_outlines.png")
save(SF / "40x_to_100x/reference_location.png", "sift_locate_40_100.png")
save(SF / "comparison/reference_10x_all_locations.png", "sift_all_locations.png")
save(S / "live_session_20261126_180714/mosaic_exports/mosaic.png", "stitch_strip.jpg",
     crop=(0, 115, 2700, 405))          # the band with real pixels over the full width
save(SF / "40x_to_100x/matches.png", "sift_matches_40_100.png", max_w=2400)
save(RL / "outputs/gui_smoke_normal/02_MONOLAYER_MOVE_LEFT_.png", "rl_gui_sim.jpg",
     crop=(0, 0, 1080, 562))

# ---------------------------------------------------------------- scan maps
from PyQt6.QtCore import Qt  # noqa: E402
from PyQt6.QtGui import QImage, QPainter  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from src.live.scan_map import ScanMap  # noqa: E402
from src.ui.scan_map_panel import ScanMapPanel  # noqa: E402

app = QApplication.instance() or QApplication(sys.argv)


def trim(im, pad=26):
    """Drop the panel's header line, cut to the drawn content, re-pad evenly."""
    im = im.crop((0, 26, im.width, im.height))
    px = im.load()
    w, h = im.size
    xs = [x for x in range(w) if any(px[x, y] != (16, 16, 16) for y in range(0, h, 4))]
    ys = [y for y in range(h) if any(px[x, y] != (16, 16, 16) for x in range(0, w, 4))]
    body = im.crop((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    out = Image.new("RGB", (body.width + 2 * pad, body.height + 2 * pad), (16, 16, 16))
    out.paste(body, (pad, pad))
    return out


def render(session, out, size, live, holes):
    sm = ScanMap.load(REPO / "outputs" / session / "scan_map.json")
    panel = ScanMapPanel(follow=False)
    panel.setFixedSize(*size)
    panel.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    cov = sm.coverage_summary(cell_fraction=0.125, min_hole_cells=2)
    if holes:
        panel.set_holes([(hd["x"], hd["y"], hd["w"], hd["h"]) for hd in cov["holes"]])
    # sweeps=[] : the start-marker loop leaves the painter brush set, which
    # overpaints every footprint fill (cosmetic bug, reported - not fixed here)
    panel.set_data(sm.fields(), explore_fields=sm.explore_fields(), sweeps=[])
    region = sm.monolayer_region()
    panel.set_region(region)
    panel.set_live(live)
    panel.show()
    for _ in range(3):
        app.processEvents()
    panel.reset_view()
    for _ in range(3):
        app.processEvents()
    img = QImage(size[0], size[1], QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.black)
    pt = QPainter(img)
    panel.render(pt)
    pt.end()
    tmp = OUT / "_tmp_map.png"
    img.save(str(tmp))
    im = trim(Image.open(tmp).convert("RGB"))
    im.save(OUT / out)
    print(f"{out:<28} {im.size[0]}x{im.size[1]}  fields={len(sm.fields())} "
          f"region_cells={int(region.mono.sum())} holes={len(cov['holes'])}")
    tmp.unlink()
    panel.close()


sm = ScanMap.load(REPO / "outputs" / "live_session_20261014_151826" / "scan_map.json")
last = sorted(sm.fields(), key=lambda f: f.t_capture)[-1]
render("live_session_20261014_151826", "map_survey_40x.png", (1800, 700),
       {"x": last.x, "y": last.y, "w": 800.0, "h": 448.0, "valid": True, "status": "OK",
        "scale": 1.0, "objective_state": "SURVEY_40X"}, holes=True)

S100 = 0.408   # 100x view = camera frame x 0.408 (800x448 -> 327x183 map px)
render("live_session_20261204_111230", "map_one_map_100x.png", (2400, 560),
       {"x": -5442.0, "y": -109.2, "w": 800.0 * S100, "h": 448.0 * S100, "valid": True,
        "status": "OK", "scale": S100, "objective_state": "EXPLORING_100X"}, holes=False)

# ---------------------------------------------------------------- RL navigation app
# A separate process: the RL app imports its own copy of the project's "src" package,
# which must not be mixed with the main project's modules loaded above.
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "prep_rl_figs.py")], check=True)
