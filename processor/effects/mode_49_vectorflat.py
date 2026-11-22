# processor/effects/mode_49_vectorflat.py
"""
Плоская векторизация (2D-минимализм): для каждого цвета палитры строится маска,
контуры упрощаются и сглаживаются, слои рисуются от большего к меньшему.
Если указан out_dir — рядом сохраняется настоящий SVG (масштабируется без потерь).
Рассчитан на уже квантованное изображение (после KMeans), RGB uint8.
"""
import os
import cv2
import numpy as np


def _chaikin(pts, iters=2):
    """Сглаживание полилинии срезанием углов (замкнутая)."""
    p = pts.astype(np.float32)
    for _ in range(iters):
        if len(p) < 3:
            break
        nxt = np.roll(p, -1, axis=0)
        q = 0.75 * p + 0.25 * nxt
        r = 0.25 * p + 0.75 * nxt
        p = np.empty((len(p) * 2, 2), np.float32)
        p[0::2], p[1::2] = q, r
    return p


def _layer_polys(mask, min_area, simplify, smooth_iters, pad=4):
    """Маска -> список контуров (внешние и дыры вместе, для even-odd заливки).
    Маска расширяется за кадр (replicate), чтобы сглаживание не скругляло края кадра."""
    mask = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE,
                                      offset=(-pad, -pad))
    if hier is None:
        return []
    hier = hier[0]
    polys = []
    for i, c in enumerate(contours):
        is_hole = hier[i][3] != -1
        area = cv2.contourArea(c)
        if area < (min_area * 0.5 if is_hole else min_area):
            continue
        c = cv2.approxPolyDP(c, simplify, True)
        if len(c) < 3:
            continue
        polys.append(_chaikin(c.reshape(-1, 2), smooth_iters))
    return polys


def apply_vectorflat(img, w=None, h=None, out_dir=None, base_name=None,
                     min_area_frac=0.0002,   # доля кадра: пятна меньше выкидываются
                     mask_blur=1.6,          # сглаживание краёв маски (px сигма)
                     simplify=1.2,           # упрощение контура approxPolyDP
                     smooth_iters=2,         # итерации сглаживания углов
                     grow=1,                 # перекрытие слоёв, чтобы не было щелей
                     outline=0,              # толщина тёмной обводки (0 = выкл.)
                     export_svg=True):
    if img is None:
        return None
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    min_area = max(4.0, min_area_frac * W * H)

    flat = img.reshape(-1, 3)
    colors, inv, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(H, W)
    order = np.argsort(-counts)                      # крупные слои — вниз

    canvas = np.empty_like(img)
    canvas[:] = colors[order[0]]                     # фон — самый частый цвет
    layers = [(tuple(int(x) for x in colors[order[0]]), None)]

    kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8) if grow > 0 else None
    for ci in order[1:]:
        mask = (inv == ci).astype(np.uint8) * 255
        if mask_blur > 0:
            mask = cv2.GaussianBlur(mask, (0, 0), mask_blur)
            mask = (mask > 127).astype(np.uint8) * 255
        if kernel is not None:
            mask = cv2.dilate(mask, kernel)
        polys = _layer_polys(mask, min_area, simplify, smooth_iters)
        if not polys:
            continue
        col = tuple(int(x) for x in colors[ci])
        # fillPoly заливает по even-odd -> дыры вырезаются корректно
        cv2.fillPoly(canvas, [np.round(p).astype(np.int32) for p in polys],
                     col, lineType=cv2.LINE_AA)
        if outline > 0:
            dark = tuple(int(c * 0.45) for c in col)
            cv2.polylines(canvas, [np.round(p).astype(np.int32) for p in polys],
                          True, dark, int(outline), cv2.LINE_AA)
        layers.append((col, polys))

    if export_svg and out_dir and base_name:
        os.makedirs(out_dir, exist_ok=True)
        bg = layers[0][0]
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
               f'viewBox="0 0 {W} {H}">',
               f'<rect width="{W}" height="{H}" fill="rgb{bg}"/>']
        for col, polys in layers[1:]:
            d = " ".join("M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in p) + "Z"
                         for p in polys)
            out.append(f'<path fill="rgb{col}" fill-rule="evenodd" d="{d}"/>')
        out.append("</svg>")
        path = os.path.join(out_dir, f"{base_name}_flat.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        print(f" Flat SVG: {path}")

    return canvas