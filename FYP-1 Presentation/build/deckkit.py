"""deckkit - one slide spec, two backends.

Every primitive is emitted both to python-pptx (the deliverable) and to a PIL
raster (the layout preview), from the same geometry, so the preview can be
checked for overflow without a PowerPoint/LibreOffice render.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

W, H = 13.333, 7.5
SANS, MONO = "Segoe UI", "Consolas"
LH = {SANS: 1.33, MONO: 1.17}            # single line height in em
FONT_DIR = Path(r"C:\Windows\Fonts")
FONT_FILES = {(SANS, False): "segoeui.ttf", (SANS, True): "segoeuib.ttf",
              (MONO, False): "consola.ttf", (MONO, True): "consolab.ttf"}
TOKEN = re.compile(r"\S+\s*")


def rgb(hexstr: str) -> tuple[int, int, int]:
    return tuple(int(hexstr[i:i + 2], 16) for i in (0, 2, 4))


def _plain(shape) -> None:
    """Drop the theme style reference of a shape or connector. Its effect style is an
    outer shadow that LibreOffice draws although spPr asks for no effects."""
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


@lru_cache(maxsize=None)
def _pfont(font: str, bold: bool, px: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / FONT_FILES[(font, bold)]), max(2, px))


@dataclass
class R:
    text: str
    size: float | None = None
    bold: bool | None = None
    color: str | None = None
    font: str | None = None
    italic: bool = False


@dataclass
class Para:
    runs: list
    align: str | None = None
    after: float = 0.0            # inches
    before: float = 0.0
    spacing: float | None = None


def _paras(content) -> list[Para]:
    if isinstance(content, str):
        return [Para([R(line)]) for line in content.split("\n")]
    out = []
    for item in content:
        if isinstance(item, str):
            out.append(Para([R(item)]))
        elif isinstance(item, Para):
            out.append(item)
        elif isinstance(item, (list, tuple)):
            out.append(Para([x if isinstance(x, R) else R(x) for x in item]))
        else:
            out.append(Para([item]))
    return out


@dataclass
class Text:
    x: float
    y: float
    w: float
    h: float
    paras: list
    size: float
    color: str
    font: str = SANS
    bold: bool = False
    align: str = "l"
    anchor: str = "t"
    spacing: float = 1.0
    name: str = ""


@dataclass
class Line:
    segs: list                  # [(text, R)]
    left: float                 # inches, relative to the box
    top: float
    height: float
    width: float


def _run_fmt(r: R, t: Text):
    return (r.font or t.font, bool(r.bold if r.bold is not None else t.bold),
            r.size or t.size, r.color or t.color, r.italic)


def layout_text(t: Text, scale: float) -> list[Line]:
    """Greedy word wrap with the real font metrics. Returns laid-out lines."""
    maxw = t.w * scale
    lines: list[Line] = []
    y = 0.0
    for para in t.paras:
        y += para.before
        spacing = para.spacing if para.spacing is not None else t.spacing
        toks = []
        for r in para.runs:
            font, bold, size, color, italic = _run_fmt(r, t)
            px = size / 72.0 * scale
            for m in TOKEN.finditer(r.text):
                toks.append([m.group(0), _pfont(font, bold, px), (color, italic), font, size])
        if not toks:
            continue
        cur: list = []

        def width(seq, trim_last=True):
            tot = 0.0
            for i, tk in enumerate(seq):
                s = tk[0]
                if trim_last and i == len(seq) - 1:
                    s = s.rstrip()
                tot += tk[1].getlength(s)
            return tot

        def flush():
            nonlocal cur, y
            while cur and not cur[-1][0].strip():
                cur.pop()
            if not cur:
                return
            size = max(tk[4] for tk in cur)
            font = cur[0][3]
            lh = size / 72.0 * LH[font] * spacing
            lines.append(Line([(tk[0].rstrip() if i == len(cur) - 1 else tk[0], tk)
                               for i, tk in enumerate(cur)], 0.0, y, lh, width(cur) / scale))
            y += lh
            cur = []

        for tk in toks:
            if cur and width(cur + [tk]) > maxw:
                flush()
                tk[0] = tk[0].lstrip()
            if not cur and tk[1].getlength(tk[0].rstrip()) > maxw:
                # one token longer than the box: break by characters
                part = ""
                for ch in tk[0]:
                    if tk[1].getlength(part + ch) > maxw and part:
                        cur = [[part, tk[1], tk[2], tk[3], tk[4]]]
                        flush()
                        part = ch
                    else:
                        part += ch
                cur = [[part, tk[1], tk[2], tk[3], tk[4]]]
                continue
            cur.append(tk)
        flush()
        y += para.after
    total = y
    shift = {"t": 0.0, "m": (t.h - total) / 2.0, "b": t.h - total}[t.anchor]
    out = []
    for ln in lines:
        align = t.align
        left = {"l": 0.0, "c": (t.w - ln.width) / 2.0, "r": t.w - ln.width}[align]
        out.append(Line(ln.segs, left, ln.top + shift, ln.height, ln.width))
    return out


@dataclass
class Pic:
    x: float
    y: float
    w: float
    h: float
    path: str
    mode: str = "contain"        # contain | cover
    name: str = ""


@dataclass
class Cell:
    text: str | list = ""
    align: str = "l"
    bold: bool = False
    color: str | None = None
    size: float | None = None
    fill: str | None = None
    font: str = SANS


@dataclass
class Table:
    x: float
    y: float
    col_w: list
    row_h: list
    rows: list                     # [[str | Cell]]
    size: float = 13.0
    header_size: float | None = None
    header_fill: str = "2B1119"
    header_color: str = "FFFFFF"
    body_color: str = "221A1D"
    line_color: str = "D8CBCE"
    name: str = ""


def _cell(c) -> Cell:
    return c if isinstance(c, Cell) else Cell(c)


def table_cell_text(tb: Table, c: Cell) -> Text:
    size = c.size or tb.size
    color = c.color or tb.body_color
    return Text(0, 0, 1, 1, _paras(c.text), size, color, c.font, c.bold, c.align, "m", 1.0)


class Slide:
    def __init__(self, deck, number: int, dark: bool, name: str):
        self.deck, self.number, self.name = deck, number, name
        self.ops: list = []
        bg = deck.INK if dark else "FFFFFF"
        self.prs = deck.prs.slides.add_slide(deck.prs.slide_layouts[6])
        self.prs.background.fill.solid()
        self.prs.background.fill.fore_color.rgb = RGBColor.from_string(bg)
        self.img = Image.new("RGB", (round(W * deck.scale), round(H * deck.scale)), rgb(bg))
        self.draw = ImageDraw.Draw(self.img)

    # ------------------------------------------------------------ helpers
    def _text_spec(self, x, y, w, h, content, **kw) -> Text:
        paras = _paras(content)
        first = paras[0].runs[0]
        spec = Text(x, y, w, h, paras, kw.get("size", 16), kw.get("color", self.deck.TEXT),
                    kw.get("font", SANS), kw.get("bold", False), kw.get("align", "l"),
                    kw.get("anchor", "t"), kw.get("spacing", 1.0), kw.get("name", ""))
        if kw.get("after") is not None:
            for p in spec.paras[:-1]:
                p.after = kw["after"]
        return spec

    def text(self, x, y, w, h, content, **kw):
        t = self._text_spec(x, y, w, h, content, **kw)
        self.ops.append(t)
        lines = layout_text(t, self.deck.scale)
        need = (lines[-1].top + lines[-1].height) if lines else 0.0
        if need > h + 0.02 or any(ln.width > t.w + 0.005 for ln in lines):
            self.deck.overflow.append((self.number, t.name or content_short(content),
                                       round(need, 2), round(h, 2)))
        for ln in lines:
            px = (t.x + ln.left) * self.deck.scale
            for seg, tk in ln.segs:
                base = (t.y + ln.top) * self.deck.scale + tk[1].getmetrics()[0]
                self.draw.text((px, base), seg, font=tk[1], fill=rgb(tk[2][0]), anchor="ls")
                px += tk[1].getlength(seg)
        box = self.prs.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = box.text_frame
        tf.word_wrap = True
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE,
                              "b": MSO_ANCHOR.BOTTOM}[t.anchor]
        for i, para in enumerate(t.paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[
                para.align or t.align]
            p.line_spacing = para.spacing if para.spacing is not None else t.spacing
            p.space_after = Inches(para.after)
            p.space_before = Inches(para.before)
            for r in para.runs:
                run = p.add_run()
                run.text = r.text
                font, bold, size, color, italic = _run_fmt(r, t)
                f = run.font
                f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
                f.color.rgb = RGBColor.from_string(color)
        return need

    def rect(self, x, y, w, h, fill=None, line=None, lw=1.0, radius=0.0, dash=False):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        s = self.prs.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        _plain(s)
        s.shadow.inherit = False
        if radius:
            s.adjustments[0] = min(0.5, radius / max(0.01, min(w, h)))
        if fill:
            s.fill.solid()
            s.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = RGBColor.from_string(line)
            s.line.width = Pt(lw)
            if dash:
                s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            s.line.fill.background()
        x0, y0, x1, y1 = (v * self.deck.scale for v in (x, y, x + w, y + h))
        if radius:
            self.draw.rounded_rectangle([x0, y0, x1, y1], radius=radius * self.deck.scale,
                                        fill=rgb(fill) if fill else None,
                                        outline=rgb(line) if line else None,
                                        width=max(1, round(lw * self.deck.scale / 72)))
        else:
            self.draw.rectangle([x0, y0, x1, y1], fill=rgb(fill) if fill else None,
                                outline=rgb(line) if line else None,
                                width=max(1, round(lw * self.deck.scale / 72)))
        return s

    def oval(self, x, y, w, h, fill=None, line=None, lw=1.0):
        s = self.prs.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
        _plain(s)
        s.shadow.inherit = False
        if fill:
            s.fill.solid()
            s.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            s.fill.background()
        if line:
            s.line.color.rgb = RGBColor.from_string(line)
            s.line.width = Pt(lw)
        else:
            s.line.fill.background()
        self.draw.ellipse([x * self.deck.scale, y * self.deck.scale,
                           (x + w) * self.deck.scale, (y + h) * self.deck.scale],
                          fill=rgb(fill) if fill else None,
                          outline=rgb(line) if line else None,
                          width=max(1, round(lw * self.deck.scale / 72)))

    def line(self, x1, y1, x2, y2, color, lw=1.0, dash=False, arrow=False):
        c = self.prs.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                          Inches(x2), Inches(y2))
        _plain(c)
        c.line.color.rgb = RGBColor.from_string(color)
        c.line.width = Pt(lw)
        if dash:
            c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if arrow:
            ln = c.line._get_or_add_ln()
            end = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
            ln.append(end)
        sc = self.deck.scale
        p1, p2 = (x1 * sc, y1 * sc), (x2 * sc, y2 * sc)
        px = max(1, round(lw * sc / 72))
        if dash:
            n = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            ux, uy = (p2[0] - p1[0]) / n, (p2[1] - p1[1]) / n
            d = 0.0
            while d < n:
                e = min(n, d + 7 * px)
                self.draw.line([(p1[0] + ux * d, p1[1] + uy * d),
                                (p1[0] + ux * e, p1[1] + uy * e)], fill=rgb(color), width=px)
                d = e + 5 * px
        else:
            self.draw.line([p1, p2], fill=rgb(color), width=px)
        if arrow:
            n = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) or 1.0
            ux, uy = (p2[0] - p1[0]) / n, (p2[1] - p1[1]) / n
            a = max(7.0, px * 3.6)
            bx, by = p2[0] - ux * a, p2[1] - uy * a
            self.draw.polygon([(p2[0], p2[1]), (bx - uy * a * 0.45, by + ux * a * 0.45),
                               (bx + uy * a * 0.45, by - ux * a * 0.45)], fill=rgb(color))

    def pic(self, path, x, y, w, h, mode="contain", name=""):
        self.ops.append(Pic(x, y, w, h, str(path), mode, name))
        im = Image.open(path).convert("RGB")
        iw, ih = im.size
        ab, ai = w / h, iw / ih
        if mode == "cover":
            if ai > ab:                       # image wider: crop the sides
                vis = ab / ai
                cx0 = iw * (1 - vis) / 2
                box = (cx0, 0, iw - cx0, ih)
                crop = ((1 - vis) / 2, 0.0, (1 - vis) / 2, 0.0)
            else:
                vis = ai / ab
                cy0 = ih * (1 - vis) / 2
                box = (0, cy0, iw, ih - cy0)
                crop = (0.0, (1 - vis) / 2, 0.0, (1 - vis) / 2)
            rx, ry, rw, rh = x, y, w, h
            pic = self.prs.shapes.add_picture(str(path), Inches(x), Inches(y),
                                              Inches(w), Inches(h))
            pic.crop_left, pic.crop_top, pic.crop_right, pic.crop_bottom = crop
            im = im.crop(tuple(round(v) for v in box))
        else:
            if ai > ab:
                rw, rh = w, w / ai
            else:
                rh, rw = h, h * ai
            rx, ry = x + (w - rw) / 2, y + (h - rh) / 2
            pic = self.prs.shapes.add_picture(str(path), Inches(rx), Inches(ry),
                                              Inches(rw), Inches(rh))
        pic.name = name or Path(path).stem
        im = im.resize((max(1, round(rw * self.deck.scale)), max(1, round(rh * self.deck.scale))),
                       Image.LANCZOS)
        self.img.paste(im, (round(rx * self.deck.scale), round(ry * self.deck.scale)))
        return rx, ry, rw, rh

    def brackets(self, x, y, w, h, color=None, arm=0.2, lw=1.5):
        color = color or self.deck.PRIMARY
        for (ax, ay, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1),
                                 (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
            self.line(ax, ay, ax + dx * arm, ay, color, lw)
            self.line(ax, ay, ax, ay + dy * arm, color, lw)

    def table(self, x, y, col_w, rows, row_h, **kw):
        row_h = [row_h] * len(rows) if isinstance(row_h, (int, float)) else list(row_h)
        tb = Table(x, y, col_w, row_h, rows, **kw)
        self.ops.append(tb)
        shape = self.prs.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y),
                                          Inches(sum(col_w)), Inches(sum(row_h)))
        tbl = shape.table
        pr = tbl._tbl.tblPr
        pr.set("firstRow", "0")
        pr.set("bandRow", "0")
        for el in pr.findall(qn("a:tableStyleId")):
            pr.remove(el)
        sid = pr.makeelement(qn("a:tableStyleId"), {})
        sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"      # No Style, No Grid
        pr.append(sid)
        for i, cwd in enumerate(col_w):
            tbl.columns[i].width = Inches(cwd)
        hsize = kw.get("header_size") or kw.get("size", 13.0)
        cy = y
        for ri, row in enumerate(rows):
            tbl.rows[ri].height = Inches(row_h[ri])
            header = ri == 0
            cx = x
            for ci, raw in enumerate(row):
                c = _cell(raw)
                cell = tbl.cell(ri, ci)
                if header:
                    c.bold, c.color, c.fill = True, tb.header_color, tb.header_fill
                    c.size = c.size or hsize
                else:
                    c.color = c.color or tb.body_color
                c.size = c.size or tb.size
                cell.margin_left = cell.margin_right = Inches(0.09)
                cell.margin_top = cell.margin_bottom = Inches(0.03)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string(c.fill or "FFFFFF")
                if not header:
                    self._cell_border(cell, tb.line_color, 0.75)
                tf = cell.text_frame
                tf.word_wrap = True
                for pi, para in enumerate(_paras(c.text)):
                    p = tf.paragraphs[0] if pi == 0 else tf.add_paragraph()
                    p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER,
                                   "r": PP_ALIGN.RIGHT}[c.align]
                    for r in para.runs:
                        run = p.add_run()
                        run.text = r.text
                        f = run.font
                        f.name = c.font
                        f.size = Pt(r.size or c.size)
                        f.bold = bool(r.bold if r.bold is not None else c.bold)
                        f.color.rgb = RGBColor.from_string(r.color or c.color)
                # preview
                sc = self.deck.scale
                x0, y0, x1, y1 = (v * sc for v in (cx, cy, cx + col_w[ci], cy + row_h[ri]))
                self.draw.rectangle([x0, y0, x1, y1], fill=rgb(c.fill or "FFFFFF"))
                t = table_cell_text(tb, c)
                t.w, t.h = col_w[ci] - 0.18, row_h[ri] - 0.06
                t.size, t.color, t.font = c.size, c.color or tb.body_color, c.font
                lines = layout_text(t, sc)
                need = (lines[-1].top + lines[-1].height) if lines else 0.0
                if need > t.h + 0.02:
                    self.deck.overflow.append((self.number, f"table:{content_short(c.text)}",
                                               round(need, 2), round(t.h, 2)))
                for ln in lines:
                    px = x0 + 0.09 * sc + ln.left * sc
                    for seg, tk in ln.segs:
                        base = y0 + 0.03 * sc + ln.top * sc + tk[1].getmetrics()[0]
                        self.draw.text((px, base), seg, font=tk[1], fill=rgb(tk[2][0]), anchor="ls")
                        px += tk[1].getlength(seg)
                cx += col_w[ci]
            cy += row_h[ri]
        rules = []
        yy = y
        for ri in range(len(rows)):
            yy += row_h[ri]
            rules.append((yy, tb.header_fill if ri == 0 else tb.line_color))
        for ry, col in reversed(rules[1:]):
            for ci in range(len(col_w)):
                cx = x + sum(col_w[:ci])
                self.line(cx, ry, cx + col_w[ci], ry, col, 0.75)
        self.line(x, rules[0][0], x + sum(col_w), rules[0][0], tb.header_fill, 0.75)
        return tb

    @staticmethod
    def _cell_border(cell, color, width_pt):
        tcPr = cell._tc.get_or_add_tcPr()
        for e in tcPr.findall(qn("a:lnB")):
            tcPr.remove(e)
        ln = tcPr.makeelement(qn("a:lnB"), {"w": str(int(width_pt * 12700)), "cap": "flat",
                                            "cmpd": "sng", "algn": "ctr"})
        fill = ln.makeelement(qn("a:solidFill"), {})
        clr = fill.makeelement(qn("a:srgbClr"), {"val": color})
        fill.append(clr)
        ln.append(fill)
        ln.append(ln.makeelement(qn("a:prstDash"), {"val": "solid"}))
        after = [qn(t) for t in ("a:lnTlToBr", "a:lnBlToTr", "a:cell3D", "a:noFill",
                                 "a:solidFill", "a:gradFill", "a:blipFill", "a:pattFill",
                                 "a:grpFill", "a:headers", "a:extLst")]
        idx = len(tcPr)
        for i, ch in enumerate(tcPr):
            if ch.tag in after:
                idx = i
                break
        tcPr.insert(idx, ln)

    def notes(self, text):
        self.prs.notes_slide.notes_text_frame.text = text

    def check_bounds(self):
        for op in self.ops:
            if isinstance(op, Pic):
                w, h = op.w, op.h
            elif isinstance(op, Table):
                w, h = sum(op.col_w), sum(op.row_h)
            else:
                w, h = op.w, op.h
            if op.x < -0.01 or op.y < -0.01 or op.x + w > W + 0.01 or op.y + h > H + 0.01:
                self.deck.out_of_bounds.append((self.number, op.__class__.__name__,
                                                round(op.x, 2), round(op.y, 2),
                                                round(op.x + w, 2), round(op.y + h, 2)))


def content_short(c):
    s = c if isinstance(c, str) else " ".join(getattr(r, "text", str(r)) for r in c)
    return s[:48].replace("\n", " ")


class Deck:
    def __init__(self, scale=150, **colors):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.scale = scale
        self.INK, self.PRIMARY, self.ACCENT = "2B1119", "8E2338", "1E9E5A"
        self.TEXT, self.MUTED, self.RULE, self.TINT = "221A1D", "6F6266", "D8CBCE", "F7EEF0"
        self.PRIMARY_L, self.PRIMARY_XL, self.INK2 = "C9707F", "E8C9CF", "3E1A24"
        self.ON_DARK, self.ON_DARK_MUTED = "FFFFFF", "E3C4CC"
        for k, v in colors.items():
            setattr(self, k, v)
        self.overflow: list = []
        self.out_of_bounds: list = []
        self.n = 0
        self.slides: list[Slide] = []

    def slide(self, dark=False, name=""):
        self.n += 1
        s = Slide(self, self.n, dark, name)
        self.slides.append(s)
        return s

    def save(self, pptx_path, preview_dir=None):
        self.prs.save(str(pptx_path))
        if preview_dir:
            Path(preview_dir).mkdir(parents=True, exist_ok=True)
            for s in self.slides:
                d = ImageDraw.Draw(s.img)
                bad = {name for (n, name, _, _) in self.overflow if n == s.number}
                if bad:
                    for op in s.ops:
                        if isinstance(op, Text) and (op.name in bad):
                            d.rectangle([op.x * self.scale, op.y * self.scale,
                                         (op.x + op.w) * self.scale,
                                         (op.y + op.h) * self.scale], outline=(255, 0, 200),
                                        width=3)
                s.img.save(Path(preview_dir) / f"slide-{s.number:02d}.png")
        return self.overflow, self.out_of_bounds
