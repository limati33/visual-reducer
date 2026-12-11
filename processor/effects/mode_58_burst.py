# processor/effects/mode_58_burst.py
"""
Лучи: каждая цветовая область получает собственный «взрыв» — расходящиеся
от её центра чередующиеся светлые и тёмные лучи (как на манга-фонах).
Чем больше область, тем больше лучей. Вход: RGB uint8.
"""
import cv2
import numpy as np


def apply_burst(img, w=None, h=None, out_dir=None, base_name=None,
                min_area_frac=0.0006,   # области меньше этой доли кадра остаются плоскими
                ray_px=14.0,            # ширина луча на «краю» области (px при ~768)
                contrast=0.16,          # разница светлого и тёмного луча
                fade_center=0.35,       # доля центра, где лучи затухают (0 = без затухания)
                outline=1.0):           # толщина контура между областями (px, 0 = выкл.)
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    min_area = max(30, int(min_area_frac * W * H))

    out = img.astype(np.float32)
    colors, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(H, W)
    rng = np.random.default_rng(58)

    for ci in range(len(colors)):
        mask = (inv == ci).astype(np.uint8)
        if mask.sum() < min_area:
            continue
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for li in range(1, n):
            x0, y0, bw, bh, area = stats[li]
            if area < min_area:
                continue
            pad = 1
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(W, x0 + bw + pad), min(H, y0 + bh + pad)
            comp = (lab[ya:yb, xa:xb] == li)
            dt = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 3)
            my, mx = np.unravel_index(int(np.argmax(dt)), dt.shape)   # «полюс» области
            rmax = float(dt[my, mx])
            gy, gx = np.mgrid[ya:yb, xa:xb]
            dx = gx - (xa + mx)
            dy = gy - (ya + my)
            r = np.hypot(dx, dy)
            R = max(rmax, 1.0)
            nrays = int(np.clip(round(2 * np.pi * (R + 0.5 * np.sqrt(area / np.pi)) / (ray_px * S)),
                                8, 72))
            nrays += nrays % 2
            th = np.arctan2(dy, dx) + rng.uniform(0, 2 * np.pi)
            band = np.floor(th / (2 * np.pi) * nrays).astype(np.int32) % 2
            sgn = band * 2.0 - 1.0
            fade = 1.0
            if fade_center > 0:
                fade = np.clip(r / (fade_center * (R + 1.0)), 0, 1)
            gain = 1.0 + contrast * sgn * fade
            sub = out[ya:yb, xa:xb]
            sub[comp] = sub[comp] * gain[comp][:, None]

    result = np.clip(out, 0, 255)
    if outline > 0:
        e = np.zeros((H, W), np.uint8)
        e[:, 1:] |= (inv[:, 1:] != inv[:, :-1])
        e[1:, :] |= (inv[1:, :] != inv[:-1, :])
        kk = max(1, int(round(outline * S)))
        if kk > 1:
            e = cv2.dilate(e, np.ones((kk, kk), np.uint8))
        a = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 0.5 * S)[..., None]
        result = result * (1 - 0.65 * a)
    return np.clip(result, 0, 255).astype(np.uint8)
