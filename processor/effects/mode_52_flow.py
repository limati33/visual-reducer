# processor/effects/mode_52_flow.py
"""
Течение: картинка собирается из тысяч коротких изогнутых штрихов, которые
текут вдоль структуры изображения. Цвет штриха — цвет участка. Вход: RGB uint8.

Два режима направления (параметр follow):
  "gradient" — (по умолчанию) вдоль краёв по градиенту яркости, в плоских
               зонах штрихи закручиваются вокруг центра кадра;
  "regions"  — вдоль границ цветовых областей (хорошо для плоского аниме-арта:
               штрихи повторяют пряди и складки и не выходят за свою область).
"""
import cv2
import numpy as np


def apply_flow(img, w=None, h=None, out_dir=None, base_name=None,
               follow="gradient",   # "gradient" | "regions"
               strokes=11000,       # число штрихов
               length=12,           # шагов на штрих
               step=2.2,            # длина шага (px при ~768)
               width=0.5,           # толщина штриха относительно шага сетки семян
               smooth=5.0,          # сглаживание поля направлений (px при ~768)
               background=0.14,     # режим gradient: яркость плоской подложки
               underlay=0.62):      # режим regions: яркость подложки-картинки
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    by_regions = (follow == "regions")

    code = (img[..., 0].astype(np.int32) << 16) | (img[..., 1].astype(np.int32) << 8) | img[..., 2]

    if by_regions:
        # --- направление вдоль границ цветовых областей ---
        edge = np.zeros((H, W), np.uint8)
        edge[:, 1:] |= (code[:, 1:] != code[:, :-1])
        edge[1:, :] |= (code[1:, :] != code[:-1, :])
        dt = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 3)
        dt = cv2.GaussianBlur(dt, (0, 0), 1.5 * S)
        gx = cv2.Sobel(dt, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt, cv2.CV_32F, 0, 1, ksize=3)
        jxx, jyy, jxy = gx * gx, gy * gy, gx * gy
        sg = max(0.6, min(smooth, 2.5) * S)
    else:
        # --- направление вдоль краёв по градиенту яркости ---
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gray = cv2.GaussianBlur(gray, (0, 0), 1.5 * S)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        th0 = np.arctan2(yy - H / 2.0, xx - W / 2.0)
        eps = 0.04 * float((gx * gx + gy * gy).max() + 1e-6)
        jxx = gx * gx + eps * np.cos(th0) ** 2
        jyy = gy * gy + eps * np.sin(th0) ** 2
        jxy = gx * gy + eps * np.cos(th0) * np.sin(th0)
        sg = smooth * S

    jxx = cv2.GaussianBlur(jxx, (0, 0), sg)
    jyy = cv2.GaussianBlur(jyy, (0, 0), sg)
    jxy = cv2.GaussianBlur(jxy, (0, 0), sg)
    ang = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    fx = np.cos(ang).astype(np.float32)
    fy = np.sin(ang).astype(np.float32)

    if by_regions:
        canvas = (img.astype(np.float32) * underlay).astype(np.uint8)
    else:
        colors, counts = np.unique(img.reshape(-1, 3), axis=0, return_counts=True)
        bg = (colors[np.argmax(counts)].astype(np.float32) * background).astype(np.uint8)
        canvas = np.empty_like(img)
        canvas[:] = bg

    rng = np.random.default_rng(52)
    spacing = (W * H / float(strokes)) ** 0.5
    gxs = np.arange(spacing / 2, W, spacing)
    gys = np.arange(spacing / 2, H, spacing)
    seeds = np.array([(x, y) for y in gys for x in gxs], np.float32)
    seeds += rng.uniform(-spacing / 2, spacing / 2, seeds.shape).astype(np.float32)
    seeds[:, 0] = np.clip(seeds[:, 0], 0, W - 1)
    seeds[:, 1] = np.clip(seeds[:, 1], 0, H - 1)
    rng.shuffle(seeds)

    st = step * S
    thick = max(1, int(round(spacing * width)))

    def trace(x, y, sign, n):
        pts = []
        px, py = fx[int(y), int(x)] * sign, fy[int(y), int(x)] * sign
        c0 = code[int(y), int(x)]
        for _ in range(n):
            ix, iy = int(x), int(y)
            vx, vy = fx[iy, ix], fy[iy, ix]
            if vx * px + vy * py < 0:        # держим направление
                vx, vy = -vx, -vy
            px, py = vx, vy
            x += vx * st
            y += vy * st
            if x < 0 or y < 0 or x > W - 1 or y > H - 1:
                break
            if by_regions and code[int(y), int(x)] != c0:
                break                         # не выходим за свою цветовую область
            pts.append((x, y))
        return pts

    half = max(2, length // 2)
    for sx, sy in seeds:
        col = tuple(int(v) for v in img[int(sy), int(sx)])
        back = trace(sx, sy, -1, half)[::-1]
        fwd = trace(sx, sy, 1, half)
        pts = back + [(sx, sy)] + fwd
        if len(pts) < 2:
            continue
        arr = np.round(np.array(pts, np.float32) * 8).astype(np.int32)
        cv2.polylines(canvas, [arr.reshape(-1, 1, 2)], False, col, thick,
                      cv2.LINE_AA, 3)

    return canvas
