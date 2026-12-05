"""Dataset inspection: per-image brightness/contrast stats + contact sheets.

Usage: python -I inspect_dataset.py <dataset_dir> <out_dir>
"""
import collections
import os
import re
import sys

import cv2
import numpy as np


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".jpg"))
    rows = []
    by_cls = collections.defaultdict(list)
    for n in names:
        m = re.match(r"BS_(THIN|MONO|THICK)_S(\d+)_I(\d+)\.jpg$", n)
        if not m:
            print("UNRECOGNISED NAME", n)
            continue
        c, s, i = m.groups()
        img = cv2.imread(os.path.join(data_dir, n), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.GaussianBlur(cv2.resize(gray, (480, 270), interpolation=cv2.INTER_AREA), (5, 5), 0)
        t, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        occ = float((small < t).mean())
        row = dict(name=n, cls=c, slide=s, idx=int(i), shape=img.shape[:2],
                   mean=float(gray.mean()), std=float(gray.std()),
                   p1=float(np.percentile(gray, 1)), p99=float(np.percentile(gray, 99)),
                   occ=occ, otsu=float(t),
                   focus=float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        rows.append(row)
        by_cls[c].append((row, img))

    print(f"{'class':6} {'slide':5} {'n':>3} {'mean':>14} {'std':>14} {'occ':>18} {'focus':>12}")
    for c in ("THICK", "MONO", "THIN"):
        for s in ("001", "002", "003"):
            rs = [r for r in rows if r["cls"] == c and r["slide"] == s]
            if not rs:
                continue
            f = lambda k: f"{min(r[k] for r in rs):.2f}-{max(r[k] for r in rs):.2f}"
            print(f"{c:6} {s:5} {len(rs):>3} {f('mean'):>14} {f('std'):>14} {f('occ'):>18} {f('focus'):>12}")

    print("\nper-image:")
    for r in rows:
        print(f"{r['name']:24} mean={r['mean']:6.1f} std={r['std']:5.1f} p1={r['p1']:5.1f} p99={r['p99']:5.1f} "
              f"occ={r['occ']:.3f} focus={r['focus']:9.0f}")

    # contact sheets: one per class, all images, labelled thumbnails
    tw, th = 384, 216
    for c in ("THICK", "MONO", "THIN"):
        items = sorted(by_cls[c], key=lambda t: (t[0]["slide"], t[0]["idx"]))
        cols = 6
        rws = (len(items) + cols - 1) // cols
        sheet = np.full((rws * (th + 18), cols * tw, 3), 30, np.uint8)
        for k, (r, img) in enumerate(items):
            t = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            y, x = (k // cols) * (th + 18), (k % cols) * tw
            sheet[y:y + th, x:x + tw] = t
            cv2.putText(sheet, f"S{r['slide']} I{r['idx']:03d} m{r['mean']:.0f} o{r['occ']:.2f}", (x + 4, y + th + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        out = os.path.join(out_dir, f"sheet_{c}.jpg")
        cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("wrote", out, sheet.shape)

    # one slide from each class side by side at higher res for visual detail
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
