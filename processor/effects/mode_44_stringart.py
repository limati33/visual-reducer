# processor/effects/mode_44_stringart.py
import cv2
import numpy as np

def apply_stringart(img, w=None, h=None, out_dir=None, base_name=None,
                   dot_size=10, palette=None, **kwargs):
    h_img, w_img = img.shape[:2]

    # 1. Цветовое разделение RGB -> CMYK
    rgb = img.astype(np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    k = 1.0 - np.maximum(np.maximum(r, g), b)
    c = (1.0 - r - k) / (1.0 - k + 1e-8)
    m = (1.0 - g - k) / (1.0 - k + 1e-8)
    y = (1.0 - b - k) / (1.0 - k + 1e-8)

    channels = [c, m, y, k]
    angles = [15, 75, 0, 45]  # Стандартные углы поворота каналов растра
    colors = [
        np.array([0, 255, 255]),   # Cyan
        np.array([255, 0, 255]),   # Magenta
        np.array([255, 255, 0]),   # Yellow
        np.array([0, 0, 0])        # Key / Black
    ]

    canvas = np.full((h_img, w_img, 3), 255, dtype=np.float32)

    # 2. Отрисовка точечных растров по каналам
    for ch, angle, color in zip(channels, angles, colors):
        M = cv2.getRotationMatrix2D((w_img / 2, h_img / 2), angle, 1.0)
        rotated_ch = cv2.warpAffine(ch, M, (w_img, h_img), flags=cv2.INTER_LINEAR)

        dots_mask = np.zeros((h_img, w_img), dtype=np.float32)

        for cy in range(0, h_img, dot_size):
            for cx in range(0, w_img, dot_size):
                patch = rotated_ch[cy:cy + dot_size, cx:cx + dot_size]
                if patch.size == 0:
                    continue
                val = np.mean(patch)
                radius = int(val * (dot_size / 2.0) * 1.2)
                if radius > 0:
                    cv2.circle(dots_mask, (cx + dot_size // 2, cy + dot_size // 2), radius, 1.0, -1)

        M_inv = cv2.getRotationMatrix2D((w_img / 2, h_img / 2), -angle, 1.0)
        dots_mask = cv2.warpAffine(dots_mask, M_inv, (w_img, h_img), flags=cv2.INTER_LINEAR)

        # Субтрактивное наложение красок
        ink = (1.0 - (dots_mask[..., None] * (1.0 - color / 255.0)))
        canvas *= ink

    out = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)

    # 3. Применение палитры при наличии
    if palette is not None and len(palette) > 0:
        pixels = out.reshape(-1, 3)
        dists = np.linalg.norm(pixels[:, None, :] - palette[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        out = palette[nearest].reshape(h_img, w_img, 3)

    return out