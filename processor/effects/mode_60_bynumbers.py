# processor/effects/mode_60_bynumbers.py
"""
Раскраска по номерам: белый лист, контуры цветовых областей и в каждой
области — номер её цвета (1 — самый частый цвет, дальше по убыванию).
Номера ставятся в самой «широкой» точке области. Вход: RGB uint8.
"""
import cv2
import numpy as np


def apply_bynumbers(img, w=None, h=None, out_dir=None, base_name=None,
                    min_area_frac=0.00018,   # области меньше доли кадра без номера
                    line=1.3,                # толщина контура (px при ~768)
                    tint=0.0,                # 0 — чистый лист, 0.15 — лёгкий намёк цветом
                    paper=(250, 248, 242),
                    ink=(70, 70, 78),
                    min_text_px=7,           # минимальная высота цифры
                    smooth=1.8):             # сглаживание областей (убирает зерно), px при ~768; 0 = выкл.
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    min_area = max(20, int(min_area_frac * W * H))

    colors, inv, counts = np.unique(img.reshape(-1, 3), axis=0,
                                    return_inverse=True, return_counts=True)
    inv = inv.reshape(H, W)
    if smooth > 0 and len(colors) <= 40:
        # «мода по окрестности»: каждый пиксель получает самый частый цвет вокруг
        best = np.full((H, W), -1.0, np.float32)
        idx = np.zeros((H, W), np.int32)
        sig = max(0.6, smooth * S)
        for c in range(len(colors)):
            b = cv2.GaussianBlur((inv == c).astype(np.float32), (0, 0), sig)
            m = b > best
            best[m] = b[m]
            idx[m] = c
        inv = idx
        counts = np.bincount(inv.ravel(), minlength=len(colors))
    rank = np.empty(len(colors), np.int32)
    rank[np.argsort(-counts)] = np.arange(1, len(colors) + 1)   # 1 = самый частый

    canvas = np.empty_like(img)
    canvas[:] = paper
    if tint > 0:
        canvas = (canvas.astype(np.float32) * (1 - tint) + img.astype(np.float32) * tint).astype(np.uint8)

    # --- контуры между областями ---
    e = np.zeros((H, W), np.uint8)
    e[:, 1:] |= (inv[:, 1:] != inv[:, :-1])
    e[1:, :] |= (inv[1:, :] != inv[:-1, :])
    kk = max(1, int(round(line * S)))
    if kk > 1:
        e = cv2.dilate(e, np.ones((kk, kk), np.uint8))
    a = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 0.45 * S)[..., None]
    canvas = (canvas.astype(np.float32) * (1 - a) + np.array(ink, np.float32) * a).astype(np.uint8)

    # --- номера ---
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_col = tuple(int(c) for c in ink)
    for ci in range(len(colors)):
        mask = (inv == ci).astype(np.uint8)
        if mask.sum() < min_area:
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        txt = str(int(rank[ci]))
        (tw, th), base = cv2.getTextSize(txt, font, 1.0, 1)
        for li in range(1, n):
            x0, y0, bw, bh, area = stats[li]
            if area < min_area:
                continue
            xa, ya = max(0, x0 - 1), max(0, y0 - 1)
            xb, yb = min(W, x0 + bw + 1), min(H, y0 + bh + 1)
            comp = (lab[ya:yb, xa:xb] == li).astype(np.uint8)
            dt = cv2.distanceTransform(comp, cv2.DIST_L2, 3)
            my, mx = np.unravel_index(int(np.argmax(dt)), dt.shape)
            rad = float(dt[my, mx])
            fs = min(rad * 1.5 / tw, rad * 1.1 / th)         # влезает в круг радиуса rad
            fs = min(fs, 1.4 * S)
            if fs * th < min_text_px:
                continue
            thick = 1 if fs < 1.1 * S else 2
            (tw2, th2), _ = cv2.getTextSize(txt, font, fs, thick)
            org = (int(xa + mx - tw2 / 2), int(ya + my + th2 / 2))
            cv2.putText(canvas, txt, org, font, fs, text_col, thick, cv2.LINE_AA)

    return canvas
