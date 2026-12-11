# processor/effects/mode_54_polarmosaic.py
"""
Радар: мозаика в полярных координатах. Картинка разбивается на кольца и
сектора, каждая ячейка получает цвет своего участка. Получается мишень
или радарный экран, собранный из «кирпичиков». Вход: RGB uint8.
Реализовано через cv2.remap (без warpPolar), чтобы результат не зависел
от версии OpenCV.
"""
import cv2
import numpy as np


def apply_polarmosaic(img, w=None, h=None, out_dir=None, base_name=None,
                      rings=30,           # колец
                      sectors=110,        # секторов
                      gap=1,              # щель между ячейками (px в полярном кадре)
                      log_scale=False,    # True — кольца растут к краю (туннель)
                      gap_dark=0.35):     # насколько темнеет щель
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    maxr = float(np.hypot(W, H)) / 2.0 * 1.001
    K = max(4.0, maxr / 2.0)                   # для log-режима: внутренний радиус ~2px

    cell = 16
    Rpx, Apx = rings * cell, sectors * cell

    def radius_of(rho):                        # полярная координата -> радиус в px
        if log_scale:
            return maxr * np.power(K, rho / Rpx - 1.0)
        return rho / Rpx * maxr

    # 1) центры ячеек -> цвета из исходной картинки
    rho_c = (np.arange(rings) + 0.5) * cell
    ang_c = (np.arange(sectors) + 0.5) * cell / Apx * 2 * np.pi
    rr = radius_of(rho_c)[None, :]
    px = np.clip(np.round(cx + rr * np.cos(ang_c)[:, None]), 0, W - 1).astype(int)
    py = np.clip(np.round(cy + rr * np.sin(ang_c)[:, None]), 0, H - 1).astype(int)
    cells = img[py, px]                                        # (sectors, rings, 3)

    # 2) мозаика в полярном кадре + щели
    mosaic = cv2.resize(cells, (Rpx, Apx), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    if gap > 0:
        gx = (np.arange(Rpx) % cell) < gap
        gy = (np.arange(Apx) % cell) < gap
        mosaic[gy[:, None] | gx[None, :]] *= (1.0 - gap_dark)
    pad = 2                                                    # «склейка» по углу
    mosaic = np.vstack([mosaic[-pad:], mosaic, mosaic[:pad]])

    # 3) обратное отображение: для каждого пикселя кадра — координаты в мозаике
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx, dy = xx + 0.5 - cx, yy + 0.5 - cy
    r = np.hypot(dx, dy)
    th = np.mod(np.arctan2(dy, dx), 2 * np.pi)
    if log_scale:
        rho = Rpx * (1.0 + np.log(np.maximum(r, 1e-3) / maxr) / np.log(K))
    else:
        rho = r / maxr * Rpx
    map_x = np.clip(rho, 0, Rpx - 1).astype(np.float32)
    map_y = (th / (2 * np.pi) * Apx + pad).astype(np.float32)

    out = cv2.remap(mosaic, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0, 255).astype(np.uint8)
