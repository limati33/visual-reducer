# processor/effects/mode_55_dice.py
"""
Игральные кости: каждая ячейка — костяшка, цвет — цвет участка, а число
точек (1–6) зависит от яркости. Из далека виден портрет, вблизи — сотни
костей. Вход: RGB uint8.
"""
import cv2
import numpy as np

_PIPS = {
    1: [(0.5, 0.5)],
    2: [(0.28, 0.28), (0.72, 0.72)],
    3: [(0.26, 0.26), (0.5, 0.5), (0.74, 0.74)],
    4: [(0.28, 0.28), (0.72, 0.28), (0.28, 0.72), (0.72, 0.72)],
    5: [(0.27, 0.27), (0.73, 0.27), (0.5, 0.5), (0.27, 0.73), (0.73, 0.73)],
    6: [(0.3, 0.25), (0.7, 0.25), (0.3, 0.5), (0.7, 0.5), (0.3, 0.75), (0.7, 0.75)],
}


def apply_dice(img, w=None, h=None, out_dir=None, base_name=None,
               cells=30,           # костей по ширине
               margin=0.07,        # щель между костями (доля клетки)
               bg=0.08):
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    c = max(12.0, W / float(cells))
    nx, ny = int(W // c), int(H // c)
    if nx < 1 or ny < 1:
        return img
    ox, oy = (W - nx * c) / 2.0, (H - ny * c) / 2.0

    small = cv2.resize(img, (nx, ny), interpolation=cv2.INTER_AREA)
    lum = (0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) / 255.0

    lo, hi = np.percentile(lum, (3, 97))
    lum = np.clip((lum - lo) / max(hi - lo, 0.05), 0, 1)

    colors, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    bgc = (colors[np.argmax(counts)].astype(np.float32) * bg).astype(np.uint8)
    canvas = np.empty_like(img)
    canvas[:] = bgc

    f = 8
    m = margin * c
    pr = max(1.2, c * 0.1)
    for j in range(ny):
        for i in range(nx):
            col = small[j, i]
            x0, y0 = ox + i * c, oy + j * c
            p0 = (int(round((x0 + m) * f)), int(round((y0 + m) * f)))
            p1 = (int(round((x0 + c - m) * f)), int(round((y0 + c - m) * f)))
            cv2.rectangle(canvas, p0, p1, (int(col[0]), int(col[1]), int(col[2])),
                          -1, cv2.LINE_AA, 3)
            n = 1 + int(min(5, lum[j, i] * 6.0))
            pip = (12, 12, 12) if lum[j, i] > 0.42 else (240, 240, 240)
            inner = c - 2 * m
            for ux, uy in _PIPS[n]:
                cv2.circle(canvas,
                           (int(round((x0 + m + ux * inner) * f)),
                            int(round((y0 + m + uy * inner) * f))),
                           int(round(pr * f)), pip, -1, cv2.LINE_AA, 3)

    return canvas
