# processor/effects/mode_45_emboss.py
import cv2
import numpy as np

def apply_emboss(img, w=None, h=None, out_dir=None, base_name=None,
                     grid_step=7, line_length=12, palette=None, **kwargs):
    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # 1. Вычисление градиентов для определения направления линий
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    # Направление штриха перпендикулярно градиенту (вдоль контуров)
    angles = np.arctan2(gy, gx) + np.pi / 2.0

    canvas = np.zeros_like(img)

    # 2. Отрисовка направленных штрихов по сетке
    y_coords = np.arange(grid_step // 2, h_img, grid_step)
    x_coords = np.arange(grid_step // 2, w_img, grid_step)

    for y in y_coords:
        for x in x_coords:
            angle = angles[y, x]
            color = img[y, x].tolist()

            dx = int(np.cos(angle) * (line_length / 2.0))
            dy = int(np.sin(angle) * (line_length / 2.0))

            p1 = (max(0, min(w_img - 1, x - dx)), max(0, min(h_img - 1, y - dy)))
            p2 = (max(0, min(w_img - 1, x + dx)), max(0, min(h_img - 1, y + dy)))

            cv2.line(canvas, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)

    # 3. Квантование по палитре при наличии
    if palette is not None and len(palette) > 0:
        pixels = canvas.reshape(-1, 3)
        dists = np.linalg.norm(pixels[:, None, :] - palette[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        canvas = palette[nearest].reshape(h_img, w_img, 3)

    return canvas