# processor/effects/mode_56_weave.py
"""
Плетение: картинка «вплетена» в ткань — горизонтальные и вертикальные нити
чередуются в шахматном порядке (нить сверху / нить снизу). Цвет нити —
цвет участка, у нитей есть объём (затемнение к краям и в местах
перекрестий) и лёгкая волокнистость. Вход: RGB uint8.
"""
import cv2
import numpy as np


def apply_weave(img, w=None, h=None, out_dir=None, base_name=None,
                cells=36,           # нитей по ширине
                gap=0.08,           # щель между нитями (доля клетки)
                fiber=0.05,         # заметность волокон
                gap_dark=0.12):     # яркость щели относительно цвета нити
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    c = max(6.0, W / float(cells))
    nx, ny = int(np.ceil(W / c)), int(np.ceil(H / c))

    cx = ((np.arange(nx) + 0.5) * c).astype(int).clip(0, W - 1)
    cy = ((np.arange(ny) + 0.5) * c).astype(int).clip(0, H - 1)
    cell_col = img[cy][:, cx]                                  # (ny, nx, 3)

    X = np.arange(W, dtype=np.float32) / c
    Y = np.arange(H, dtype=np.float32) / c
    I = np.floor(X).astype(np.int32)
    J = np.floor(Y).astype(np.int32)
    u = (X - I)[None, :]                                       # (1, W)
    v = (Y - J)[:, None]                                       # (H, 1)
    col = cell_col[J][:, I].astype(np.float32)                 # (H, W, 3)
    horiz = (((J[:, None] + I[None, :]) % 2) == 0)             # (H, W)

    across = np.where(horiz, v, u)                             # поперёк нити
    along = np.where(horiz, u, v)                              # вдоль нити
    tt = np.clip((across - gap) / max(1e-3, 1 - 2 * gap), 0, 1)
    body = (across > gap) & (across < 1 - gap)

    shade = 0.55 + 0.45 * np.sin(np.pi * tt)                   # объём нити
    shade *= 0.72 + 0.28 * np.sqrt(np.clip(np.sin(np.pi * along), 0, 1))   # тень у перекрестий
    shade *= 1.0 + fiber * np.sin(tt * 64.0 + np.where(horiz, 0.0, 1.7))   # волокна

    out = col * shade[..., None]
    out = np.where(body[..., None], out, col * gap_dark)
    return np.clip(out, 0, 255).astype(np.uint8)
