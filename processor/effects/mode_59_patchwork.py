# processor/effects/mode_59_patchwork.py
"""
Лоскутное шитьё: каждая цветовая область — отдельный лоскут ткани.
У лоскутов есть фактура нитей, «стёганый» объём (края темнее, центр
светлее), шов по границе и пунктир стежков по контуру внутри.
Картинка остаётся полностью узнаваемой. Вход: RGB uint8.
"""
import cv2
import numpy as np


def apply_patchwork(img, w=None, h=None, out_dir=None, base_name=None,
                    smooth=1.6,            # убирает зерно/мелкие пятна (px при ~768); 0 = выкл.
                    puff=0.20,             # «стёганость»: насколько края темнее центра
                    puff_size=14.0,        # ширина зоны объёма у края (px при ~768)
                    weave=0.06,            # заметность фактуры ткани
                    weave_period=3.0,      # шаг нитей (px при ~768)
                    seam=0.55,             # затемнение шва по границе (0..1)
                    stitch_inset=4.0,      # отступ стежков от края (px при ~768)
                    stitch_dash=7.0,       # длина стежка (px при ~768)
                    stitch_gap=5.0,        # промежуток между стежками (px при ~768)
                    min_area_frac=0.0005): # лоскуты меньше доли кадра без стежков
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0

    colors, inv = np.unique(img.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(H, W)
    K = len(colors)

    if smooth > 0 and K <= 40:                    # мода по окрестности — убираем зерно
        best = np.full((H, W), -1.0, np.float32)
        idx = np.zeros((H, W), np.int32)
        sig = max(0.6, smooth * S)
        for c in range(K):
            b = cv2.GaussianBlur((inv == c).astype(np.float32), (0, 0), sig)
            m = b > best
            best[m] = b[m]
            idx[m] = c
        inv = idx

    base = colors[inv].astype(np.float32)         # заливка по сглаженным областям

    # --- границы областей и расстояние до них ---
    edge = np.zeros((H, W), np.uint8)
    edge[:, 1:] |= (inv[:, 1:] != inv[:, :-1])
    edge[1:, :] |= (inv[1:, :] != inv[:-1, :])
    dt = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)

    # --- объём лоскута ---
    ps = max(2.0, puff_size * S)
    t = np.clip(dt / ps, 0, 1)
    shade = (1.0 - puff) + puff * np.sqrt(t)
    out = base * shade[..., None]

    # --- фактура ткани: перекрещенные нити ---
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    k = 2 * np.pi / max(1.5, weave_period * S)
    tex = np.sin(xx * k) * np.sin(yy * k)         # «клетка» нитей
    tex += 0.5 * np.sin((xx + yy) * k * 0.5)
    out *= (1.0 + weave * tex)[..., None]

    # --- шов по границе ---
    a = cv2.GaussianBlur(edge.astype(np.float32), (0, 0), 0.8 * S)
    a = np.clip(a * 2.2, 0, 1)[..., None]
    out = out * (1 - seam * a)
    canvas = np.clip(out, 0, 255).astype(np.uint8)

    # --- стежки по контуру внутри каждого лоскута ---
    inset = max(2, int(round(stitch_inset * S)))
    dash = max(2, int(round(stitch_dash * S)))
    gap = max(2, int(round(stitch_gap * S)))
    thick = max(1, int(round(1.3 * S)))
    min_area = max(60, int(min_area_frac * W * H))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1, 2 * inset + 1))

    for ci in range(K):
        mask = (inv == ci).astype(np.uint8)
        if int(mask.sum()) < min_area:
            continue
        col = colors[ci].astype(np.float32)
        lum = (0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]) / 255.0
        thread = col * 0.55 if lum > 0.5 else np.minimum(255.0, col * 1.45 + 38.0)
        thread = tuple(int(v) for v in thread)
        shadow = tuple(int(v * 0.45) for v in col)

        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for li in range(1, n):
            x0, y0, bw, bh, area = stats[li]
            if area < min_area:
                continue
            pad = inset + 2
            xa, ya = max(0, x0 - pad), max(0, y0 - pad)
            xb, yb = min(W, x0 + bw + pad), min(H, y0 + bh + pad)
            comp = (lab[ya:yb, xa:xb] == li).astype(np.uint8)
            comp = cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            er = cv2.erode(comp, ker)
            if er.sum() < 20:
                continue
            cnts, _ = cv2.findContours(er, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for c in cnts:
                pts = c.reshape(-1, 2).astype(np.float32) + [xa - 1, ya - 1]
                if len(pts) < dash + 2:
                    continue
                for i in range(0, len(pts), dash + gap):
                    seg = pts[i:i + dash + 1]
                    if len(seg) < 2:
                        continue
                    arr = np.round(seg * 8).astype(np.int32).reshape(-1, 1, 2)
                    off = np.array([[[0, 8]]], np.int32)           # тень стежка на 1px вниз
                    cv2.polylines(canvas, [arr + off], False, shadow, thick, cv2.LINE_AA, 3)
                    cv2.polylines(canvas, [arr], False, thread, thick, cv2.LINE_AA, 3)

    return canvas
