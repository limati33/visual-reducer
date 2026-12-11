# processor/effects/mode_57_jigsaw.py
"""
Пазл: картинка нарезана на детали головоломки с «замками». У каждой детали
своя лёгкая яркость, по краям — фаска (свет сверху-слева, тень снизу-справа)
и тёмный шов. Вход: RGB uint8.
"""
import cv2
import numpy as np


def _knob_edge(rng):
    """Профиль одного шва в единицах стороны детали: (t вдоль, n наружу)."""
    dt_ = rng.uniform(-0.05, 0.05)           # смещение замка вдоль шва
    hh = rng.uniform(0.13, 0.17)             # вынос головки
    cx_, cy_ = 0.5 + dt_, hh
    r = 0.108
    n1 = (cx_ - 0.06, 0.06)
    a0 = np.arctan2(n1[1] - cy_, n1[0] - cx_)         # от левой «шейки»
    a1 = np.arctan2(n1[1] - cy_, (2 * cx_ - n1[0]) - cx_)   # к правой
    a0 = a0 + 2 * np.pi if a0 < 0 else a0
    a1 = a1 + 2 * np.pi if a1 < 0 else a1
    # идём по дуге через верх (убывание угла), как бы ни лежали a0/a1
    if a1 > a0:
        a1 -= 2 * np.pi
    ang = np.linspace(a0, a1, 18)
    arc = [(cx_ + r * np.cos(a), cy_ + r * np.sin(a)) for a in ang]
    pts = [(0.0, 0.0), (0.34 + dt_, 0.0), (0.41 + dt_, 0.022), n1] + arc + \
          [(2 * cx_ - n1[0], n1[1]), (0.59 + dt_, 0.022), (0.66 + dt_, 0.0), (1.0, 0.0)]
    p = np.array(pts, np.float32)
    for _ in range(2):                         # сглаживаем стыки (открытая кривая)
        q = 0.75 * p[:-1] + 0.25 * p[1:]
        r_ = 0.25 * p[:-1] + 0.75 * p[1:]
        out = np.empty((len(q) * 2 + 2, 2), np.float32)
        out[0], out[-1] = p[0], p[-1]
        out[1:-1:2], out[2:-1:2] = q, r_
        p = out
    return p


def apply_jigsaw(img, w=None, h=None, out_dir=None, base_name=None,
                 cols=11,              # деталей по ширине
                 seam=1.6,             # толщина шва (px при ~768)
                 bevel=5.0,            # ширина фаски (px при ~768)
                 bevel_strength=0.30,
                 piece_variation=0.05, # разброс яркости между деталями
                 supersample=2):
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    S = max(H, W) / 768.0
    p = W / float(cols)
    rows = max(2, int(round(H / p)))
    py = H / float(rows)
    rng = np.random.default_rng(57)

    ss = max(1, int(supersample))
    sh = 3
    k = ss * (1 << sh)
    mask = np.zeros((H * ss, W * ss), np.uint8)
    lw = max(1, int(round(seam * S * ss)))

    def poly(pts):
        arr = np.round(np.asarray(pts, np.float32) * k).astype(np.int32)
        cv2.polylines(mask, [arr.reshape(-1, 1, 2)], False, 255, lw, cv2.LINE_AA, sh)

    # рамка
    poly([(0, 0), (W - 1, 0), (W - 1, H - 1), (0, H - 1), (0, 0)])
    # горизонтальные швы (между строками)
    for j in range(1, rows):
        for i in range(cols):
            e = _knob_edge(rng)
            sg = 1.0 if rng.random() < 0.5 else -1.0
            x0, y0 = i * p, j * py
            poly(np.column_stack([x0 + e[:, 0] * p, y0 + sg * e[:, 1] * py * (p / py)]))
    # вертикальные швы
    for i in range(1, cols):
        for j in range(rows):
            e = _knob_edge(rng)
            sg = 1.0 if rng.random() < 0.5 else -1.0
            x0, y0 = i * p, j * py
            poly(np.column_stack([x0 + sg * e[:, 1] * p, y0 + e[:, 0] * py]))

    if ss > 1:
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_AREA)

    # --- детали = связные области вне швов ---
    free = (mask < 128).astype(np.uint8)
    n, labels = cv2.connectedComponents(free, connectivity=4)
    gain = 1.0 + rng.uniform(-piece_variation, piece_variation, n).astype(np.float32)
    gain[0] = 1.0
    out = img.astype(np.float32) * gain[labels][..., None]

    # --- фаска: свет сверху-слева, тень снизу-справа ---
    dt = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    bw = max(2.0, bevel * S)
    d = np.clip(dt / bw, 0, 1)
    d = cv2.GaussianBlur(d, (0, 0), 0.6 * S)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    light = -(gx + gy) * 0.5 * bw                    # источник света слева-сверху
    out *= (1.0 + bevel_strength * np.clip(light, -1, 1))[..., None]

    # --- шов ---
    a = np.clip(mask.astype(np.float32) / 255.0, 0, 1)[..., None]
    out = out * (1 - a) + (out * 0.18) * a
    return np.clip(out, 0, 255).astype(np.uint8)
