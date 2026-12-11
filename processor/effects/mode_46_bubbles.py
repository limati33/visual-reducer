# processor/effects/mode_46_bubbles.py
"""
Пузырьки (circle packing): изображение собирается из непересекающихся кругов
разного размера. Круги жадно набиваются от самых больших к самым маленьким и
не выходят за границы цветовых областей, поэтому крупные пятна — большие
пузыри, а мелкие детали (глаза, контуры) — россыпь мелких кружков.
Цвет круга берётся из квантованной палитры. Вход: RGB uint8.
"""
import cv2
import numpy as np


def apply_bubbles(img, w=None, h=None, out_dir=None, base_name=None,
                  max_radius_frac=0.03,   # макс. радиус от меньшей стороны
                  min_radius=2.0,         # мин. радиус (px при ~768, масштабируется)
                  gap=0.08,               # зазор между кругами (доля радиуса)
                  region_fit=0.9,         # насколько круг может выйти за границу цвета
                  background=0.10,        # яркость фона относительно главного цвета (0..1)
                  max_circles=6000):
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    rmax = max(4.0, max_radius_frac * min(H, W))
    rmin = max(1.2, min_radius * S)

    # --- рабочая сетка (быстрее, чем полный размер) ---
    ds = max(1.0, max(H, W) / 420.0)
    gw, gh = int(round(W / ds)), int(round(H / ds))
    small = cv2.resize(img, (gw, gh), interpolation=cv2.INTER_NEAREST)

    # граница цветовых областей -> расстояние до неё
    s32 = small.astype(np.int32)
    code = (s32[..., 0] << 16) | (s32[..., 1] << 8) | s32[..., 2]
    edge = np.zeros((gh, gw), np.uint8)
    edge[:, 1:] |= (code[:, 1:] != code[:, :-1])
    edge[1:, :] |= (code[1:, :] != code[:-1, :])
    cap = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
    cap = cap * region_fit + rmin / ds

    # свободное место: расстояние до края кадра, потом — до уже поставленных кругов
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    free = np.minimum(np.minimum(xx, gw - 1 - xx), np.minimum(yy, gh - 1 - yy)) + 1.0
    free = np.minimum(free, rmax / ds)
    r_min_g = rmin / ds

    # фон — затемнённый самый частый цвет
    colors, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
    bg = (colors[np.argmax(counts)].astype(np.float32) * background).astype(np.uint8)
    canvas = np.empty_like(img)
    canvas[:] = bg

    score = np.minimum(free, cap)
    for _ in range(max_circles):
        idx = int(np.argmax(score))
        r = float(score.flat[idx])
        if r < r_min_g:
            break
        cy, cx = divmod(idx, gw)
        col = tuple(int(c) for c in small[cy, cx])
        draw_r = r * (1.0 - gap)
        cv2.circle(canvas, (int(round(cx * ds)), int(round(cy * ds))),
                   max(1, int(round(draw_r * ds))), col, -1, cv2.LINE_AA)

        # обновляем свободное место в окне вокруг круга
        R = int(np.ceil(r + rmax / ds)) + 1
        y0, y1 = max(0, cy - R), min(gh, cy + R + 1)
        x0, x1 = max(0, cx - R), min(gw, cx + R + 1)
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) - r
        free[y0:y1, x0:x1] = np.minimum(free[y0:y1, x0:x1], d)
        score[y0:y1, x0:x1] = np.minimum(free[y0:y1, x0:x1], cap[y0:y1, x0:x1])

    return canvas
