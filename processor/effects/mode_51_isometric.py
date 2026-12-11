# processor/effects/mode_51_isometric.py
"""
Изометрия: картинка превращается в «город» из изометрических кубов.
Цвет верхней грани — цвет участка картинки, высота столбика — его яркость.
Боковые грани затемняются. Вход: RGB uint8.
"""
import cv2
import numpy as np

_SQ3 = 3 ** 0.5


def apply_isometric(img, w=None, h=None, out_dir=None, base_name=None,
                    cells=44,            # кубов по ширине кадра
                    max_height=2.2,      # высота самого яркого столбика (в рёбрах куба)
                    background=0.10):    # яркость фона
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]

    a = W / (cells * _SQ3)                       # ребро куба
    dx = a * _SQ3 / 2.0
    row_step = 1.5 * a
    col_step = a * _SQ3

    k = max(3, int(a) | 1)
    src = cv2.medianBlur(img, min(k, 31))

    colors, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    bg = (colors[np.argmax(counts)].astype(np.float32) * background).astype(np.uint8)
    canvas = np.empty_like(img)
    canvas[:] = bg

    g = (0.299 * img[::5, ::5, 0] + 0.587 * img[::5, ::5, 1] + 0.114 * img[::5, ::5, 2]) / 255.0
    lo, hi = np.percentile(g, (3, 97))
    span = max(hi - lo, 0.05)

    max_h_px = max_height * a
    n_rows = int((H + max_h_px) / row_step) + 3
    n_cols = int(W / col_step) + 3

    for r in range(-1, n_rows):
        cy = r * row_step
        shift = dx if (r % 2) else 0.0
        for c in range(-1, n_cols):
            cx = c * col_step + shift
            sx = int(min(max(cx, 0), W - 1))
            sy = int(min(max(cy, 0), H - 1))
            col = src[sy, sx].astype(np.float32)
            lum = (0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2]) / 255.0
            lum = min(max((lum - lo) / span, 0.0), 1.0)
            hp = lum * max_h_px

            top_c = tuple(int(v) for v in col)
            left_c = tuple(int(v * 0.66) for v in col)
            right_c = tuple(int(v * 0.42) for v in col)

            up = cy - hp
            top = np.array([[cx, up - a], [cx + dx, up - a / 2],
                            [cx, up], [cx - dx, up - a / 2]], np.float32)
            left = np.array([[cx - dx, up - a / 2], [cx, up],
                             [cx, cy + a], [cx - dx, cy + a / 2]], np.float32)
            right = np.array([[cx + dx, up - a / 2], [cx, up],
                              [cx, cy + a], [cx + dx, cy + a / 2]], np.float32)
            # координаты в субпиксельной сетке (shift=4) для ровных граней
            for poly, colr in ((left, left_c), (right, right_c), (top, top_c)):
                pts = np.round(poly * 16).astype(np.int32)
                cv2.fillConvexPoly(canvas, pts, colr, cv2.LINE_AA, 4)

    return canvas
